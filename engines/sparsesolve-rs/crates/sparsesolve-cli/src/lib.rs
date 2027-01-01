//! File adapters and empirical workloads for sparsesolve.
use serde_json::Value;
use sparsesolve_core::{ChainLdl, Csc};
use std::{error::Error, fs::File, io::BufReader};
pub mod regression;
pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Rectangular CSV with a header, or JSON array of arrays (header first).
pub fn table(path: &str) -> Result<(Vec<String>, Vec<Vec<String>>)> {
    let f = BufReader::new(File::open(path)?);
    let mut rows: Vec<Vec<String>> = if path.ends_with(".json") {
        let data: Vec<Vec<Value>> = serde_json::from_reader(f)?;
        data.into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|v| match v {
                        Value::String(s) => Ok(s.trim().to_owned()),
                        Value::Null => Ok(String::new()),
                        Value::Number(n) => Ok(n.to_string()),
                        _ => Err("expected numeric or string field".into()),
                    })
                    .collect::<Result<_>>()
            })
            .collect::<Result<_>>()?
    } else {
        csv::ReaderBuilder::new()
            .has_headers(false)
            .trim(csv::Trim::All)
            .from_reader(f)
            .records()
            .map(|r| Ok(r?.iter().map(String::from).collect()))
            .collect::<Result<_>>()?
    };
    if rows.len() < 2 || rows[0].is_empty() || rows.iter().any(|r| r.len() != rows[0].len()) {
        return Err("expected header and rectangular data".into());
    }
    let header = rows.remove(0);
    if header.iter().any(|s| s.is_empty())
        || header
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != header.len()
    {
        return Err("empty or repeated column name".into());
    }
    Ok((header, rows))
}
fn missing(s: &str) -> bool {
    s.is_empty()
        || s.eq_ignore_ascii_case("na")
        || s.eq_ignore_ascii_case("nan")
        || s.eq_ignore_ascii_case("null")
}
fn number(s: &str) -> Result<Option<f64>> {
    if missing(s) {
        return Ok(None);
    }
    let x = s.parse::<f64>()?;
    if !x.is_finite() {
        return Err("nonfinite value".into());
    }
    Ok(Some(x))
}

/// Coordinate system. Each row needs one RHS record. Duplicate matrix
/// coordinates are reduced by the core, missing entries are never imputed.
pub fn system(path: &str) -> Result<(Csc, Vec<f64>)> {
    let (head, rows) = table(path)?;
    if head != ["row", "column", "value"] {
        return Err("expected row,column,value".into());
    }
    let n = rows.iter().filter(|r| r[1] == "rhs").count();
    let mut b = vec![f64::NAN; n];
    let mut entries = Vec::new();
    for r in rows {
        let i = r[0].parse::<usize>()?;
        let v = number(&r[2])?.ok_or("missing system value")?;
        if r[1] == "rhs" {
            if i >= n || b[i].is_finite() {
                return Err("invalid RHS index".into());
            }
            b[i] = v;
        } else {
            entries.push((i, r[1].parse()?, v));
        }
    }
    Ok((Csc::from_triplets(n, entries)?, b))
}

/// Day-major independent first-difference penalized smoothers. Missing
/// measurements have zero precision. Edges incident to a gap use lambda.
pub struct Panel {
    pub stride: usize,
    pub diagonal: Vec<f64>,
    pub lower: Vec<f64>,
    pub rhs: Vec<f64>,
    pub labels: Vec<String>,
    pub header: Vec<String>,
}
impl Panel {
    pub fn read(path: &str, lambda: f64, scale: f64) -> Result<Self> {
        let (header, rows) = table(path)?;
        let stride = header.len() - 1;
        if stride == 0 || !lambda.is_finite() || lambda <= 0. || !scale.is_finite() || scale <= 0. {
            return Err("expected series and positive finite lambda and scale".into());
        }
        let n = stride * rows.len();
        let mut diagonal = Vec::with_capacity(n);
        let mut lower = Vec::with_capacity(n - stride);
        let mut rhs = Vec::with_capacity(n);
        let mut seen = vec![false; stride];
        let mut previous = vec![None::<f64>; stride];
        let mut labels = Vec::with_capacity(rows.len());
        for row in rows {
            if missing(&row[0]) {
                return Err("missing observation label".into());
            }
            labels.push(row[0].clone());
            for (j, s) in row[1..].iter().enumerate() {
                let v = number(s)?;
                seen[j] |= v.is_some();
                let i = rhs.len();
                rhs.push(v.unwrap_or(0.));
                diagonal.push(if v.is_some() { 1. } else { 0. });
                if i >= stride {
                    let weight = match (previous[j], v) {
                        (Some(x), Some(y)) => lambda / (1. + ((x - y) / scale).powi(2)),
                        _ => lambda,
                    };
                    if weight <= 0. {
                        return Err("edge weight underflow".into());
                    }
                    diagonal[i - stride] += weight;
                    diagonal[i] += weight;
                    lower.push(-weight);
                }
                previous[j] = v;
            }
        }
        if seen.contains(&false) {
            return Err("entirely missing series".into());
        }
        Ok(Self {
            stride,
            diagonal,
            lower,
            rhs,
            labels,
            header,
        })
    }

    pub fn solve_csv(self) -> Result<()> {
        let mut x = vec![0.; self.rhs.len()];
        ChainLdl::factor(self.diagonal, self.lower)?.solve_into(&self.rhs, &mut x)?;
        let mut w = csv::Writer::from_writer(std::io::stdout().lock());
        w.write_record(self.header)?;
        for (label, row) in self.labels.iter().zip(x.chunks_exact(self.stride)) {
            w.write_field(label)?;
            w.write_record(row.iter().map(f64::to_string))?;
        }
        w.flush()?;
        Ok(())
    }
}
