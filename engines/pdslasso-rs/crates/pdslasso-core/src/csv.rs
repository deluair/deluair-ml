//! Zero-dependency CSV table parser for numeric & categorical econometric datasets,
//! including native real-world missing-value handling (empty cells, `.`, `NA`, `NaN`, `null`).

use crate::error::{PdslassoError, Result};
use std::collections::BTreeMap;

/// Parsed tabular dataset stored by column name.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column headers in order.
    pub headers: Vec<String>,
    /// Number of data rows.
    pub nrows: usize,
    /// Raw string values per column.
    pub raw_columns: BTreeMap<String, Vec<String>>,
}

/// Complete-case extracted numeric and categorical columns after listwise deletion of missing rows.
#[derive(Debug, Clone)]
pub struct CompleteCaseData {
    /// Extracted finite numeric columns keyed by column name.
    pub numeric: BTreeMap<String, Vec<f64>>,
    /// Extracted categorical/ID columns mapped to contiguous `0..G` indices.
    pub ids: BTreeMap<String, Vec<usize>>,
    /// Original 0-based row indices retained after listwise deletion.
    pub kept_rows: Vec<usize>,
    /// Total input rows before missing-value filtering.
    pub n_total: usize,
    /// Number of complete-case rows retained.
    pub n_kept: usize,
    /// Number of rows dropped due to missing or non-finite values.
    pub n_dropped: usize,
}

/// Returns true if a trimmed CSV cell represents a missing value (Stata `.`, R `NA`, `NaN`, `null`, or blank).
#[inline]
pub fn is_missing_token(trimmed: &str) -> bool {
    if trimmed.is_empty() || trimmed == "." {
        return true;
    }
    matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "na" | "n/a" | "nan" | "null" | "none" | ".a" | ".b" | ".c"
    )
}

impl CsvTable {
    /// Parses CSV text with a header row (supports quoted fields and `\r\n` / `\n`).
    pub fn parse(input: &str) -> Result<Self> {
        let mut lines = split_csv_lines(input);
        if lines.is_empty() {
            return Err(PdslassoError::ParseError("empty CSV input".to_string()));
        }
        let header_line = lines.remove(0);
        let headers: Vec<String> = parse_csv_row(&header_line)?
            .into_iter()
            .map(|h| h.trim().trim_start_matches('\u{feff}').to_string())
            .collect();
        if headers.is_empty() {
            return Err(PdslassoError::ParseError(
                "CSV header row is empty".to_string(),
            ));
        }
        let ncols = headers.len();
        let mut cols: Vec<Vec<String>> = vec![Vec::with_capacity(lines.len()); ncols];
        let mut nrows = 0usize;
        for (line_idx, line) in lines.iter().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let cells = parse_csv_row(line)?;
            if cells.len() != ncols {
                return Err(PdslassoError::DimensionMismatch {
                    expected: ncols,
                    got: cells.len(),
                    context: format!("CSV row {}", line_idx + 2),
                });
            }
            for (c, cell) in cells.into_iter().enumerate() {
                cols[c].push(cell);
            }
            nrows += 1;
        }
        if nrows == 0 {
            return Err(PdslassoError::ParseError(
                "CSV has header but zero data rows".to_string(),
            ));
        }
        let mut raw_columns = BTreeMap::new();
        for (h, col) in headers.iter().zip(cols) {
            raw_columns.insert(h.clone(), col);
        }
        Ok(Self {
            headers,
            nrows,
            raw_columns,
        })
    }

    /// Extracts a numeric `f64` column by name (errors if any cell is missing or non-finite).
    pub fn f64_column(&self, name: &str) -> Result<Vec<f64>> {
        let opt_col = self.f64_column_opt(name)?;
        let mut out = Vec::with_capacity(opt_col.len());
        for (i, v_opt) in opt_col.into_iter().enumerate() {
            let v = v_opt.ok_or_else(|| {
                PdslassoError::InvalidInput(format!(
                    "column '{name}' row {} contains missing or non-finite value",
                    i + 1
                ))
            })?;
            out.push(v);
        }
        Ok(out)
    }

    /// Extracts an optional numeric `f64` column by name, mapping missing tokens (blank, `.`, `NA`, `NaN`, `null`) to `None`.
    pub fn f64_column_opt(&self, name: &str) -> Result<Vec<Option<f64>>> {
        let raw = self
            .raw_columns
            .get(name)
            .ok_or_else(|| PdslassoError::InvalidInput(format!("CSV missing column '{name}'")))?;
        let mut out = Vec::with_capacity(raw.len());
        for (i, s) in raw.iter().enumerate() {
            let trimmed = s.trim();
            if is_missing_token(trimmed) {
                out.push(None);
                continue;
            }
            let v: f64 = trimmed.parse().map_err(|_| {
                PdslassoError::ParseError(format!(
                    "column '{name}' row {}: cannot parse '{trimmed}' as f64",
                    i + 1
                ))
            })?;
            if v.is_finite() {
                out.push(Some(v));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// Extracts a categorical/integer ID column mapped to contiguous `0..G` cluster/FE indices.
    pub fn id_column(&self, name: &str) -> Result<Vec<usize>> {
        let raw = self
            .raw_columns
            .get(name)
            .ok_or_else(|| PdslassoError::InvalidInput(format!("CSV missing column '{name}'")))?;
        let mut map: BTreeMap<String, usize> = BTreeMap::new();
        let mut out = Vec::with_capacity(raw.len());
        for s in raw {
            let key = s.trim();
            let next_id = map.len();
            let id = *map.entry(key.to_string()).or_insert(next_id);
            out.push(id);
        }
        Ok(out)
    }

    /// Extracts an optional categorical/ID column where missing tokens map to `None`.
    pub fn id_column_opt(&self, name: &str) -> Result<Vec<Option<String>>> {
        let raw = self
            .raw_columns
            .get(name)
            .ok_or_else(|| PdslassoError::InvalidInput(format!("CSV missing column '{name}'")))?;
        let mut out = Vec::with_capacity(raw.len());
        for s in raw {
            let key = s.trim();
            if is_missing_token(key) {
                out.push(None);
            } else {
                out.push(Some(key.to_string()));
            }
        }
        Ok(out)
    }

    /// Extracts complete-case numeric and ID columns across all requested names via listwise deletion.
    pub fn extract_complete_cases(
        &self,
        numeric_cols: &[&str],
        id_cols: &[&str],
    ) -> Result<CompleteCaseData> {
        let mut parsed_num: Vec<(&str, Vec<Option<f64>>)> = Vec::with_capacity(numeric_cols.len());
        for &name in numeric_cols {
            parsed_num.push((name, self.f64_column_opt(name)?));
        }
        let mut parsed_id: Vec<(&str, Vec<Option<String>>)> = Vec::with_capacity(id_cols.len());
        for &name in id_cols {
            parsed_id.push((name, self.id_column_opt(name)?));
        }

        let mut kept_rows = Vec::with_capacity(self.nrows);
        for row in 0..self.nrows {
            let num_ok = parsed_num.iter().all(|(_, col)| col[row].is_some());
            let id_ok = parsed_id.iter().all(|(_, col)| col[row].is_some());
            if num_ok && id_ok {
                kept_rows.push(row);
            }
        }

        if kept_rows.is_empty() {
            return Err(PdslassoError::InvalidInput(
                "zero complete-case rows remaining after dropping missing values".to_string(),
            ));
        }

        let n_kept = kept_rows.len();
        let mut numeric = BTreeMap::new();
        for (name, col) in parsed_num {
            let mut vals = Vec::with_capacity(n_kept);
            for &r in &kept_rows {
                if let Some(v) = col[r] {
                    vals.push(v);
                }
            }
            numeric.insert(name.to_string(), vals);
        }

        let mut ids = BTreeMap::new();
        for (name, col) in parsed_id {
            let mut map: BTreeMap<&str, usize> = BTreeMap::new();
            let mut vals = Vec::with_capacity(n_kept);
            for &r in &kept_rows {
                if let Some(ref key) = col[r] {
                    let next_id = map.len();
                    let mapped = *map.entry(key.as_str()).or_insert(next_id);
                    vals.push(mapped);
                }
            }
            ids.insert(name.to_string(), vals);
        }

        Ok(CompleteCaseData {
            numeric,
            ids,
            kept_rows,
            n_total: self.nrows,
            n_kept,
            n_dropped: self.nrows - n_kept,
        })
    }
}

fn split_csv_lines(input: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                cur.push(ch);
                if in_quotes && chars.peek() == Some(&'"') {
                    if let Some(q2) = chars.next() {
                        cur.push(q2);
                    }
                } else {
                    in_quotes = !in_quotes;
                }
            }
            '\r' if !in_quotes => {
                if chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                lines.push(std::mem::take(&mut cur));
            }
            '\n' if !in_quotes => {
                lines.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

fn parse_csv_row(line: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    let mut at_start = true;
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && at_start {
            in_quotes = true;
            at_start = false;
        } else if ch == ',' {
            fields.push(std::mem::take(&mut cur));
            at_start = true;
        } else {
            cur.push(ch);
            at_start = false;
        }
    }
    if in_quotes {
        return Err(PdslassoError::ParseError(
            "unterminated CSV quoted field".to_string(),
        ));
    }
    fields.push(cur);
    Ok(fields)
}
