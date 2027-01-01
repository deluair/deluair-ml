//! Zero-dependency columnar data ingestion and export (CSV, Apache Arrow IPC, and minimal Parquet).

use crate::error::{CausalForestError, Result};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// In-memory columnar table of `f64` vectors with deterministic column ordering.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnTable {
    /// Number of rows across all columns.
    pub n_rows: usize,
    /// Ordered column names (`p` columns).
    pub column_names: Vec<String>,
    /// Map from column name to contiguous `Vec<f64>` of length `n_rows`.
    pub columns: BTreeMap<String, Vec<f64>>,
}

impl ColumnTable {
    /// Constructs a [`ColumnTable`] from ordered `(name, values)` pairs.
    pub fn from_pairs(pairs: Vec<(String, Vec<f64>)>) -> Result<Self> {
        if pairs.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "table requires at least one column".to_string(),
            ));
        }
        let n_rows = pairs[0].1.len();
        if n_rows == 0 {
            return Err(CausalForestError::InvalidInput(
                "table must contain at least one row".to_string(),
            ));
        }
        let mut column_names = Vec::with_capacity(pairs.len());
        let mut columns = BTreeMap::new();
        for (name, vals) in pairs {
            if vals.len() != n_rows {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "column '{name}' length {} != {n_rows}",
                    vals.len()
                )));
            }
            if columns.contains_key(&name) {
                return Err(CausalForestError::InvalidInput(format!(
                    "duplicate column name '{name}'"
                )));
            }
            column_names.push(name.clone());
            columns.insert(name, vals);
        }
        Ok(Self {
            n_rows,
            column_names,
            columns,
        })
    }

    /// Returns a reference to column `name`.
    pub fn column(&self, name: &str) -> Result<&[f64]> {
        self.columns
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| CausalForestError::InvalidInput(format!("missing column '{name}'")))
    }

    /// Automatically detects file format (Arrow IPC `ARROW1`, Parquet `PAR1`, or CSV) and reads the table.
    pub fn read_path(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| {
            CausalForestError::IoError(format!("failed to read {}: {e}", path.display()))
        })?;
        if bytes.starts_with(b"ARROW1") {
            Self::from_arrow_ipc(&bytes)
        } else if bytes.starts_with(b"PAR1") {
            Self::from_parquet(&bytes)
        } else {
            let text = std::str::from_utf8(&bytes)
                .map_err(|e| CausalForestError::IoError(format!("invalid UTF-8 in CSV: {e}")))?;
            Self::from_csv_str(text)
        }
    }

    /// Parses a CSV string with a header row into numeric `f64` columns.
    pub fn from_csv_str(csv: &str) -> Result<Self> {
        let mut lines = csv.lines().filter(|l| !l.trim().is_empty());
        let header_line = lines
            .next()
            .ok_or_else(|| CausalForestError::InvalidInput("empty CSV input".to_string()))?;
        let headers = parse_csv_row(header_line.trim_start_matches('\u{feff}'))?;
        if headers.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "CSV header contains no columns".to_string(),
            ));
        }
        let n_cols = headers.len();
        let mut cols: Vec<Vec<f64>> = vec![Vec::new(); n_cols];
        for (row_idx, line) in lines.enumerate() {
            let quoted;
            let mut simple;
            let mut escaped;
            let fields: &mut dyn Iterator<Item = &str> = if line.contains('"') {
                quoted = parse_csv_row(line)?;
                escaped = quoted.iter().map(String::as_str);
                &mut escaped
            } else {
                simple = line.split(',');
                &mut simple
            };
            let mut count = 0;
            for (c, raw) in fields.enumerate() {
                count += 1;
                if c >= n_cols {
                    break;
                }
                let trimmed = raw.trim();
                let val = if trimmed.is_empty()
                    || trimmed == "."
                    || (trimmed.len() == 2
                        && trimmed.starts_with('.')
                        && trimmed.as_bytes()[1].is_ascii_lowercase())
                    || trimmed.eq_ignore_ascii_case("na")
                    || trimmed.eq_ignore_ascii_case("nan")
                    || trimmed.eq_ignore_ascii_case("null")
                {
                    f64::NAN
                } else {
                    trimmed.parse::<f64>().map_err(|_| {
                        CausalForestError::IoError(format!(
                            "non-numeric CSV entry '{trimmed}' at row {}, col {}",
                            row_idx + 1,
                            headers[c]
                        ))
                    })?
                };
                cols[c].push(val);
            }
            if count != n_cols {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "CSV row {} expected {n_cols} fields",
                    row_idx + 1
                )));
            }
        }
        let pairs: Vec<(String, Vec<f64>)> = headers.into_iter().zip(cols).collect();
        Self::from_pairs(pairs)
    }

    /// Encodes this table as a standard Apache Arrow IPC File (`ARROW1`) byte buffer.
    ///
    /// All columns are encoded as 64-bit IEEE-754 floating-point (`Float64`) little-endian arrays
    /// with zero external dependencies, readable by `from_arrow_ipc` and `pyarrow.ipc.open_file`.
    pub fn to_arrow_ipc(&self) -> Result<Vec<u8>> {
        write_arrow_ipc_f64(self)
    }

    /// Decodes an Apache Arrow IPC File (`ARROW1`) byte buffer into a [`ColumnTable`].
    pub fn from_arrow_ipc(bytes: &[u8]) -> Result<Self> {
        read_arrow_ipc(bytes)
    }

    /// Decodes a minimal Apache Parquet (`PAR1`) byte buffer (`PLAIN`/`RLE_DICTIONARY`,
    /// `UNCOMPRESSED`/`GZIP`) into a [`ColumnTable`].
    pub fn from_parquet(bytes: &[u8]) -> Result<Self> {
        read_parquet(bytes)
    }
}

fn parse_csv_row(line: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut value = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                value.push('"');
            }
            '"' => quoted = !quoted,
            ',' if !quoted => {
                fields.push(value.trim().to_owned());
                value.clear();
            }
            _ => value.push(c),
        }
    }
    if quoted {
        return Err(CausalForestError::InvalidInput(
            "unterminated quoted CSV field".into(),
        ));
    }
    fields.push(value.trim().to_owned());
    Ok(fields)
}

// ============================================================================
// Pure-Rust Apache Arrow IPC File Reader & Writer (FlatBuffers + Buffers)
// ============================================================================

#[inline]
fn read_u16(buf: &[u8], pos: usize) -> Result<u16> {
    let s = buf
        .get(pos..pos + 2)
        .ok_or_else(|| CausalForestError::IoError("truncated u16".to_string()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_i32(buf: &[u8], pos: usize) -> Result<i32> {
    let s = buf
        .get(pos..pos + 4)
        .ok_or_else(|| CausalForestError::IoError("truncated i32".to_string()))?;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u32(buf: &[u8], pos: usize) -> Result<u32> {
    let s = buf
        .get(pos..pos + 4)
        .ok_or_else(|| CausalForestError::IoError("truncated u32".to_string()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_i64(buf: &[u8], pos: usize) -> Result<i64> {
    let s = buf
        .get(pos..pos + 8)
        .ok_or_else(|| CausalForestError::IoError("truncated i64".to_string()))?;
    Ok(i64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

const MAX_PAGE_BYTES: usize = 256 * 1024 * 1024;
const MAX_PAGE_VALUES: usize = 64 * 1024 * 1024;
const MAX_INIT_CAP: usize = 1_048_576;

fn fb_field_pos(buf: &[u8], table_pos: usize, field_idx: usize) -> Result<Option<usize>> {
    let vtable_rel = read_i32(buf, table_pos)?;
    let vtable_pos_isize = table_pos as isize - vtable_rel as isize;
    if vtable_pos_isize < 0 {
        return Err(CausalForestError::IoError(
            "invalid FlatBuffer vtable offset".to_string(),
        ));
    }
    let vtable_pos = vtable_pos_isize as usize;
    let vtable_len = read_u16(buf, vtable_pos)? as usize;
    let slot = 4 + 2 * field_idx;
    if slot + 2 > vtable_len {
        return Ok(None);
    }
    let off = read_u16(buf, vtable_pos + slot)? as usize;
    if off == 0 {
        Ok(None)
    } else {
        table_pos
            .checked_add(off)
            .filter(|&p| p <= buf.len())
            .ok_or_else(|| CausalForestError::IoError("FlatBuffer field out of bounds".to_string()))
            .map(Some)
    }
}

fn fb_read_table_ref(buf: &[u8], table_pos: usize, field_idx: usize) -> Result<Option<usize>> {
    let Some(pos) = fb_field_pos(buf, table_pos, field_idx)? else {
        return Ok(None);
    };
    let rel = read_u32(buf, pos)? as usize;
    let target = pos
        .checked_add(rel)
        .filter(|&t| t + 4 <= buf.len())
        .ok_or_else(|| {
            CausalForestError::IoError("FlatBuffer table ref out of bounds".to_string())
        })?;
    Ok(Some(target))
}

fn fb_read_string(buf: &[u8], table_pos: usize, field_idx: usize) -> Result<Option<String>> {
    let Some(pos) = fb_field_pos(buf, table_pos, field_idx)? else {
        return Ok(None);
    };
    let rel = read_u32(buf, pos)? as usize;
    let str_pos = pos.checked_add(rel).ok_or_else(|| {
        CausalForestError::IoError("FlatBuffer string offset overflow".to_string())
    })?;
    let len = read_u32(buf, str_pos)? as usize;
    let start = str_pos.checked_add(4).ok_or_else(|| {
        CausalForestError::IoError("FlatBuffer string start overflow".to_string())
    })?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| CausalForestError::IoError("FlatBuffer string end overflow".to_string()))?;
    let bytes = buf
        .get(start..end)
        .ok_or_else(|| CausalForestError::IoError("truncated FlatBuffer string".to_string()))?;
    let s = std::str::from_utf8(bytes)
        .map_err(|_| CausalForestError::IoError("invalid UTF-8 in Arrow string".to_string()))?;
    Ok(Some(s.to_string()))
}

fn fb_read_u8(buf: &[u8], table_pos: usize, field_idx: usize, default: u8) -> Result<u8> {
    match fb_field_pos(buf, table_pos, field_idx)? {
        Some(pos) => buf
            .get(pos)
            .copied()
            .ok_or_else(|| CausalForestError::IoError("truncated u8".to_string())),
        None => Ok(default),
    }
}

fn fb_read_i16(buf: &[u8], table_pos: usize, field_idx: usize, default: i16) -> Result<i16> {
    match fb_field_pos(buf, table_pos, field_idx)? {
        Some(pos) => Ok(read_u16(buf, pos)? as i16),
        None => Ok(default),
    }
}

fn fb_read_i32(buf: &[u8], table_pos: usize, field_idx: usize, default: i32) -> Result<i32> {
    match fb_field_pos(buf, table_pos, field_idx)? {
        Some(pos) => read_i32(buf, pos),
        None => Ok(default),
    }
}

fn fb_read_i64(buf: &[u8], table_pos: usize, field_idx: usize, default: i64) -> Result<i64> {
    match fb_field_pos(buf, table_pos, field_idx)? {
        Some(pos) => read_i64(buf, pos),
        None => Ok(default),
    }
}

fn fb_read_bool(buf: &[u8], table_pos: usize, field_idx: usize, default: bool) -> Result<bool> {
    Ok(fb_read_u8(buf, table_pos, field_idx, if default { 1 } else { 0 })? != 0)
}

fn fb_read_vector_pos(
    buf: &[u8],
    table_pos: usize,
    field_idx: usize,
) -> Result<Option<(usize, usize)>> {
    let Some(pos) = fb_field_pos(buf, table_pos, field_idx)? else {
        return Ok(None);
    };
    let rel = read_u32(buf, pos)? as usize;
    let vec_pos = pos.checked_add(rel).ok_or_else(|| {
        CausalForestError::IoError("FlatBuffer vector offset overflow".to_string())
    })?;
    let len = read_u32(buf, vec_pos)? as usize;
    let start = vec_pos
        .checked_add(4)
        .filter(|&s| s <= buf.len())
        .ok_or_else(|| {
            CausalForestError::IoError("FlatBuffer vector start out of bounds".to_string())
        })?;
    Ok(Some((start, len)))
}

#[derive(Debug, Clone, Copy)]
enum ArrowColType {
    Float64,
    Float32,
    Int64,
    Int32,
    Int16,
    Int8,
    UInt64,
    UInt32,
    Bool,
}

#[derive(Debug, Clone)]
struct ArrowFieldMeta {
    name: String,
    dtype: ArrowColType,
}

fn parse_arrow_schema_fields(buf: &[u8], schema_pos: usize) -> Result<Vec<ArrowFieldMeta>> {
    // Schema: field 0 = endianness, field 1 = fields (vector of table offsets)
    let Some((vec_start, len)) = fb_read_vector_pos(buf, schema_pos, 1)? else {
        return Err(CausalForestError::IoError(
            "Arrow Schema missing fields vector".to_string(),
        ));
    };
    let byte_span = len
        .checked_mul(4)
        .and_then(|b| vec_start.checked_add(b))
        .ok_or_else(|| {
            CausalForestError::IoError("Arrow Schema fields vector overflow".to_string())
        })?;
    if byte_span > buf.len() {
        return Err(CausalForestError::IoError(
            "Arrow Schema fields vector exceeds buffer bounds".to_string(),
        ));
    }
    let mut fields = Vec::with_capacity(len);
    for i in 0..len {
        let elem_pos = vec_start + 4 * i;
        let rel = read_u32(buf, elem_pos)? as usize;
        let field_pos = elem_pos
            .checked_add(rel)
            .filter(|&p| p + 4 <= buf.len())
            .ok_or_else(|| {
                CausalForestError::IoError("Arrow field offset out of bounds".to_string())
            })?;
        let name = fb_read_string(buf, field_pos, 0)?.unwrap_or_else(|| format!("col_{i}"));
        // Field.type_type = field 2, Field.type = field 3
        let type_type = fb_read_u8(buf, field_pos, 2, 0)?;
        let type_table = fb_read_table_ref(buf, field_pos, 3)?.ok_or_else(|| {
            CausalForestError::IoError(format!("Arrow field '{name}' missing type table"))
        })?;
        let dtype = match type_type {
            // 2 = Int(bitWidth: i32 @0, is_signed: bool @1)
            2 => {
                let bw = fb_read_i32(buf, type_table, 0, 64)?;
                let signed = fb_read_bool(buf, type_table, 1, true)?;
                match (bw, signed) {
                    (64, true) => ArrowColType::Int64,
                    (32, true) => ArrowColType::Int32,
                    (16, true) => ArrowColType::Int16,
                    (8, true) => ArrowColType::Int8,
                    (64, false) => ArrowColType::UInt64,
                    (32, false) => ArrowColType::UInt32,
                    _ => {
                        return Err(CausalForestError::IoError(format!(
                            "unsupported Arrow Int width {bw}"
                        )))
                    }
                }
            }
            // 3 = FloatingPoint(precision: i16 @0: 0=HALF, 1=SINGLE, 2=DOUBLE)
            3 => {
                let prec = fb_read_i16(buf, type_table, 0, 1)?;
                match prec {
                    1 => ArrowColType::Float32,
                    2 => ArrowColType::Float64,
                    _ => {
                        return Err(CausalForestError::IoError(format!(
                            "unsupported Arrow Float precision {prec}"
                        )))
                    }
                }
            }
            // 6 = Bool
            6 => ArrowColType::Bool,
            other => {
                return Err(CausalForestError::IoError(format!(
                    "unsupported Arrow column type tag {other} for '{name}'"
                )))
            }
        };
        fields.push(ArrowFieldMeta { name, dtype });
    }
    Ok(fields)
}

fn read_arrow_ipc(bytes: &[u8]) -> Result<ColumnTable> {
    if bytes.len() < 14 || !bytes.starts_with(b"ARROW1") || !bytes.ends_with(b"ARROW1") {
        return Err(CausalForestError::IoError(
            "invalid Arrow IPC file magic".to_string(),
        ));
    }
    let mut pos = 8usize; // Skip ARROW1\0\0
    let mut fields: Option<Vec<ArrowFieldMeta>> = None;
    let mut columns: Vec<Vec<f64>> = Vec::new();

    while pos + 4 <= bytes.len().saturating_sub(6) {
        let tag = read_i32(bytes, pos)?;
        let meta_len = if tag == -1 {
            pos += 4;
            if pos + 4 > bytes.len() {
                break;
            }
            let l = read_i32(bytes, pos)?;
            pos += 4;
            l
        } else {
            pos += 4;
            tag
        };
        if meta_len == 0 {
            break;
        }
        if meta_len < 0 {
            return Err(CausalForestError::IoError(
                "negative Arrow IPC metadata length".to_string(),
            ));
        }
        let meta_len = meta_len as usize;
        let meta_end = pos.checked_add(meta_len).ok_or_else(|| {
            CausalForestError::IoError("Arrow message length overflow".to_string())
        })?;
        let meta_buf = bytes
            .get(pos..meta_end)
            .ok_or_else(|| CausalForestError::IoError("truncated Arrow message".to_string()))?;
        pos = meta_end;
        while !pos.is_multiple_of(8) {
            pos += 1;
        }

        let root_off = read_u32(meta_buf, 0)? as usize;
        if root_off + 4 > meta_buf.len() {
            return Err(CausalForestError::IoError(
                "Arrow message root offset out of bounds".to_string(),
            ));
        }
        let header_type = fb_read_u8(meta_buf, root_off, 1, 0)?;
        let body_length_i64 = fb_read_i64(meta_buf, root_off, 3, 0)?;
        if body_length_i64 < 0 {
            return Err(CausalForestError::IoError(
                "negative Arrow message bodyLength".to_string(),
            ));
        }
        let body_length = usize::try_from(body_length_i64)
            .map_err(|_| CausalForestError::IoError("Arrow bodyLength overflow".to_string()))?;
        let body_end = pos.checked_add(body_length).ok_or_else(|| {
            CausalForestError::IoError("Arrow batch body end overflow".to_string())
        })?;
        let body_buf = bytes
            .get(pos..body_end)
            .ok_or_else(|| CausalForestError::IoError("truncated Arrow batch body".to_string()))?;
        pos = body_end;

        match header_type {
            // 1 = Schema
            1 => {
                let schema_pos = fb_read_table_ref(meta_buf, root_off, 2)?.ok_or_else(|| {
                    CausalForestError::IoError("missing Schema table in Arrow message".to_string())
                })?;
                let parsed_fields = parse_arrow_schema_fields(meta_buf, schema_pos)?;
                columns = vec![Vec::new(); parsed_fields.len()];
                fields = Some(parsed_fields);
            }
            // 3 = RecordBatch
            3 => {
                let flds = fields.as_ref().ok_or_else(|| {
                    CausalForestError::IoError("Arrow RecordBatch before Schema".to_string())
                })?;
                let rb_pos = fb_read_table_ref(meta_buf, root_off, 2)?.ok_or_else(|| {
                    CausalForestError::IoError("missing RecordBatch table".to_string())
                })?;
                let batch_len = fb_read_i64(meta_buf, rb_pos, 0, 0)?;
                if batch_len < 0 {
                    return Err(CausalForestError::IoError(
                        "negative Arrow RecordBatch length".to_string(),
                    ));
                }
                let n_rows = usize::try_from(batch_len).map_err(|_| {
                    CausalForestError::IoError("Arrow RecordBatch length overflow".to_string())
                })?;
                // RecordBatch.nodes (field 1) = vector of struct FieldNode { length: i64, null_count: i64 } (16B each)
                let (nodes_pos, n_nodes) =
                    fb_read_vector_pos(meta_buf, rb_pos, 1)?.ok_or_else(|| {
                        CausalForestError::IoError("RecordBatch missing nodes".to_string())
                    })?;
                // RecordBatch.buffers (field 2) = vector of struct Buffer { offset: i64, length: i64 } (16B each)
                let (bufs_pos, n_bufs) =
                    fb_read_vector_pos(meta_buf, rb_pos, 2)?.ok_or_else(|| {
                        CausalForestError::IoError("RecordBatch missing buffers".to_string())
                    })?;
                let nodes_end = n_nodes
                    .checked_mul(16)
                    .and_then(|b| nodes_pos.checked_add(b))
                    .ok_or_else(|| {
                        CausalForestError::IoError("Arrow nodes vector overflow".to_string())
                    })?;
                let bufs_end = n_bufs
                    .checked_mul(16)
                    .and_then(|b| bufs_pos.checked_add(b))
                    .ok_or_else(|| {
                        CausalForestError::IoError("Arrow buffers vector overflow".to_string())
                    })?;
                if nodes_end > meta_buf.len() || bufs_end > meta_buf.len() {
                    return Err(CausalForestError::IoError(
                        "Arrow RecordBatch descriptors exceed metadata bounds".to_string(),
                    ));
                }
                if n_nodes != flds.len() {
                    return Err(CausalForestError::DimensionMismatch(format!(
                        "Arrow RecordBatch node count {} != schema fields {}",
                        n_nodes,
                        flds.len()
                    )));
                }
                // Check optional compression (field 3): must be uncompressed (None)
                if fb_read_table_ref(meta_buf, rb_pos, 3)?.is_some() {
                    return Err(CausalForestError::IoError(
                        "compressed Arrow RecordBatch bodies are not supported".to_string(),
                    ));
                }

                let mut buf_idx = 0usize;
                for (col_idx, fld) in flds.iter().enumerate() {
                    let node_off = nodes_pos + col_idx * 16;
                    let null_count = read_i64(meta_buf, node_off + 8)?;
                    if null_count < 0 {
                        return Err(CausalForestError::IoError(
                            "negative Arrow FieldNode null_count".to_string(),
                        ));
                    }
                    if buf_idx + 2 > n_bufs {
                        return Err(CausalForestError::IoError(
                            "insufficient Arrow Buffer descriptors".to_string(),
                        ));
                    }
                    let val_buf_desc = bufs_pos + buf_idx * 16;
                    let data_buf_desc = bufs_pos + (buf_idx + 1) * 16;
                    buf_idx += 2;

                    let val_off_i64 = read_i64(meta_buf, val_buf_desc)?;
                    let val_len_i64 = read_i64(meta_buf, val_buf_desc + 8)?;
                    let data_off_i64 = read_i64(meta_buf, data_buf_desc)?;
                    let data_len_i64 = read_i64(meta_buf, data_buf_desc + 8)?;
                    if val_off_i64 < 0 || val_len_i64 < 0 || data_off_i64 < 0 || data_len_i64 < 0 {
                        return Err(CausalForestError::IoError(
                            "negative Arrow Buffer offset or length".to_string(),
                        ));
                    }
                    let val_off = usize::try_from(val_off_i64).map_err(|_| {
                        CausalForestError::IoError("Arrow val_off overflow".to_string())
                    })?;
                    let val_len = usize::try_from(val_len_i64).map_err(|_| {
                        CausalForestError::IoError("Arrow val_len overflow".to_string())
                    })?;
                    let data_off = usize::try_from(data_off_i64).map_err(|_| {
                        CausalForestError::IoError("Arrow data_off overflow".to_string())
                    })?;
                    let data_len = usize::try_from(data_len_i64).map_err(|_| {
                        CausalForestError::IoError("Arrow data_len overflow".to_string())
                    })?;

                    let val_end = val_off.checked_add(val_len).ok_or_else(|| {
                        CausalForestError::IoError("Arrow val_off+val_len overflow".to_string())
                    })?;
                    let data_end = data_off.checked_add(data_len).ok_or_else(|| {
                        CausalForestError::IoError("Arrow data_off+data_len overflow".to_string())
                    })?;

                    let val_slice = if null_count > 0 && val_len > 0 {
                        if n_rows.div_ceil(8) > val_len {
                            return Err(CausalForestError::IoError(
                                "Arrow validity bitmap smaller than n_rows".to_string(),
                            ));
                        }
                        Some(body_buf.get(val_off..val_end).ok_or_else(|| {
                            CausalForestError::IoError(
                                "truncated Arrow validity bitmap".to_string(),
                            )
                        })?)
                    } else {
                        None
                    };
                    let data_slice = body_buf.get(data_off..data_end).ok_or_else(|| {
                        CausalForestError::IoError("truncated Arrow data buffer".to_string())
                    })?;

                    let required_data_bytes = match fld.dtype {
                        ArrowColType::Float64 | ArrowColType::Int64 | ArrowColType::UInt64 => {
                            n_rows.checked_mul(8)
                        }
                        ArrowColType::Float32 | ArrowColType::Int32 | ArrowColType::UInt32 => {
                            n_rows.checked_mul(4)
                        }
                        ArrowColType::Int16 => n_rows.checked_mul(2),
                        ArrowColType::Int8 => Some(n_rows),
                        ArrowColType::Bool => Some(n_rows.div_ceil(8)),
                    }
                    .ok_or_else(|| {
                        CausalForestError::IoError("Arrow column byte size overflow".to_string())
                    })?;
                    if required_data_bytes > data_slice.len() {
                        return Err(CausalForestError::IoError(format!(
                            "Arrow data buffer too small for {n_rows} rows in column '{}'",
                            fld.name
                        )));
                    }

                    let out_col = &mut columns[col_idx];
                    out_col.reserve(n_rows);
                    for r in 0..n_rows {
                        if let Some(bm) = val_slice {
                            let byte = bm.get(r / 8).copied().unwrap_or(0);
                            if (byte >> (r % 8)) & 1 == 0 {
                                out_col.push(f64::NAN);
                                continue;
                            }
                        }
                        let v = match fld.dtype {
                            ArrowColType::Float64 => {
                                let s = data_slice.get(r * 8..r * 8 + 8).ok_or_else(|| {
                                    CausalForestError::IoError("truncated f64 buffer".to_string())
                                })?;
                                f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                            }
                            ArrowColType::Float32 => {
                                let s = data_slice.get(r * 4..r * 4 + 4).ok_or_else(|| {
                                    CausalForestError::IoError("truncated f32 buffer".to_string())
                                })?;
                                f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64
                            }
                            ArrowColType::Int64 => {
                                let s = data_slice.get(r * 8..r * 8 + 8).ok_or_else(|| {
                                    CausalForestError::IoError("truncated i64 buffer".to_string())
                                })?;
                                i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                                    as f64
                            }
                            ArrowColType::UInt64 => {
                                let s = data_slice.get(r * 8..r * 8 + 8).ok_or_else(|| {
                                    CausalForestError::IoError("truncated u64 buffer".to_string())
                                })?;
                                u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                                    as f64
                            }
                            ArrowColType::Int32 => {
                                let s = data_slice.get(r * 4..r * 4 + 4).ok_or_else(|| {
                                    CausalForestError::IoError("truncated i32 buffer".to_string())
                                })?;
                                i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64
                            }
                            ArrowColType::UInt32 => {
                                let s = data_slice.get(r * 4..r * 4 + 4).ok_or_else(|| {
                                    CausalForestError::IoError("truncated u32 buffer".to_string())
                                })?;
                                u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64
                            }
                            ArrowColType::Int16 => {
                                let s = data_slice.get(r * 2..r * 2 + 2).ok_or_else(|| {
                                    CausalForestError::IoError("truncated i16 buffer".to_string())
                                })?;
                                i16::from_le_bytes([s[0], s[1]]) as f64
                            }
                            ArrowColType::Int8 => {
                                let b = data_slice.get(r).copied().ok_or_else(|| {
                                    CausalForestError::IoError("truncated i8 buffer".to_string())
                                })?;
                                (b as i8) as f64
                            }
                            ArrowColType::Bool => {
                                let byte = data_slice.get(r / 8).copied().ok_or_else(|| {
                                    CausalForestError::IoError("truncated bool buffer".to_string())
                                })?;
                                if (byte >> (r % 8)) & 1 == 1 {
                                    1.0
                                } else {
                                    0.0
                                }
                            }
                        };
                        out_col.push(v);
                    }
                }
            }
            _ => {}
        }
    }

    let flds = fields.ok_or_else(|| {
        CausalForestError::IoError("Arrow IPC file missing Schema message".to_string())
    })?;
    let pairs: Vec<(String, Vec<f64>)> = flds
        .into_iter()
        .zip(columns)
        .map(|(f, c)| (f.name, c))
        .collect();
    ColumnTable::from_pairs(pairs)
}

// Forward-written FlatBuffer builder (writes back-to-front so offsets are exact, then reverses/copies)
struct FbBuilder {
    buf: Vec<u8>,
    vtables: Vec<Vec<u8>>,
}

impl FbBuilder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            vtables: Vec::new(),
        }
    }

    fn align(&mut self, align: usize) {
        while !self.buf.len().is_multiple_of(align) {
            self.buf.push(0);
        }
    }

    fn push_bytes(&mut self, data: &[u8]) {
        // Note: buf is built backwards! Push reversed so reversing at end yields normal order.
        for &b in data.iter().rev() {
            self.buf.push(b);
        }
    }

    fn push_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn push_i16(&mut self, v: i16) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_u32(&mut self, v: u32) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_i32(&mut self, v: i32) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_i64(&mut self, v: i64) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn offset(&self) -> usize {
        self.buf.len()
    }

    fn push_offset(&mut self, target_off: usize) {
        self.align(4);
        let rel = (self.offset() + 4 - target_off) as u32;
        self.push_u32(rel);
    }

    fn create_string(&mut self, s: &str) -> usize {
        self.align(4);
        self.push_u8(0); // null terminator
        self.push_bytes(s.as_bytes());
        let pad = (4 - (self.buf.len() % 4)) % 4;
        for _ in 0..pad {
            self.buf.push(0);
        }
        // Actually FlatBuffer string layout: [len: u32][bytes][0][pad]
        // Since we build in reverse, let's do exact reverse order:
        // Wait: reversing `self.buf` puts earliest pushed bytes at the END of the final buffer.
        // Let's make sure padding is at the end (pushed first), then NUL, then bytes, then len!
        let _ = pad;
        // Let's undo and write cleanly:
        let cur_len = self.buf.len();
        self.buf.truncate(cur_len - (s.len() + 1 + pad));
        let total = 4 + s.len() + 1;
        let tail_pad = (4 - (total % 4)) % 4;
        for _ in 0..tail_pad {
            self.buf.push(0);
        }
        self.push_u8(0);
        self.push_bytes(s.as_bytes());
        self.push_u32(s.len() as u32);
        self.offset()
    }

    fn create_offset_vector(&mut self, offsets: &[usize]) -> usize {
        self.align(4);
        for &target in offsets.iter().rev() {
            self.push_offset(target);
        }
        self.push_u32(offsets.len() as u32);
        self.offset()
    }

    fn start_table(&self, n_fields: usize) -> FbTable {
        FbTable {
            start_off: self.offset(),
            fields: vec![None; n_fields],
        }
    }

    fn add_field_u8(&mut self, tbl: &mut FbTable, idx: usize, v: u8) {
        self.push_u8(v);
        tbl.fields[idx] = Some(self.offset());
    }

    fn add_field_i16(&mut self, tbl: &mut FbTable, idx: usize, v: i16) {
        self.align(2);
        self.push_i16(v);
        tbl.fields[idx] = Some(self.offset());
    }

    fn add_field_i64(&mut self, tbl: &mut FbTable, idx: usize, v: i64) {
        self.align(8);
        self.push_i64(v);
        tbl.fields[idx] = Some(self.offset());
    }

    fn add_field_offset(&mut self, tbl: &mut FbTable, idx: usize, target: usize) {
        self.push_offset(target);
        tbl.fields[idx] = Some(self.offset());
    }

    fn end_table(&mut self, tbl: FbTable) -> usize {
        self.align(4);
        // Reserve 4-byte vtable soffset slot
        let table_data_end = tbl.start_off;
        self.push_i32(0); // placeholder for vtable_soffset
        let table_pos = self.offset();
        let obj_size = (table_pos - table_data_end) as u16;

        let mut vtable = Vec::new();
        let vtable_len = (4 + 2 * tbl.fields.len()) as u16;
        vtable.extend_from_slice(&vtable_len.to_le_bytes());
        vtable.extend_from_slice(&obj_size.to_le_bytes());
        for f in &tbl.fields {
            let slot_off = match f {
                Some(f_off) => (table_pos - f_off) as u16,
                None => 0,
            };
            vtable.extend_from_slice(&slot_off.to_le_bytes());
        }
        // Push vtable right after table_pos (i.e. BEFORE table in forward order) -> soffset is negative!
        // Wait: in FlatBuffers, soffset = table_pos - vtable_pos. If vtable is at lower address (pushed AFTER table_pos in reverse buf), soffset > 0!
        self.align(2);
        self.push_bytes(&vtable);
        let vtable_pos = self.offset();
        let soffset = (vtable_pos - table_pos) as i32;
        // Patch the 4 bytes at table_pos - 4..table_pos
        let patch_idx = table_pos - 4;
        let sb = soffset.to_le_bytes();
        // Remember buf is reversed! So the 4 bytes pushed for soffset are at buf[patch_idx..patch_idx+4] in reverse.
        self.buf[patch_idx] = sb[3];
        self.buf[patch_idx + 1] = sb[2];
        self.buf[patch_idx + 2] = sb[1];
        self.buf[patch_idx + 3] = sb[0];
        let _ = self.vtables.len();
        table_pos
    }

    fn finish(mut self, root_table: usize) -> Vec<u8> {
        self.push_offset(root_table);
        self.buf.reverse();
        while !self.buf.len().is_multiple_of(8) {
            self.buf.push(0);
        }
        self.buf
    }
}

struct FbTable {
    start_off: usize,
    fields: Vec<Option<usize>>,
}

fn build_arrow_schema_msg(col_names: &[String]) -> Vec<u8> {
    let mut fb = FbBuilder::new();
    let mut field_offs = Vec::with_capacity(col_names.len());
    for name in col_names.iter().rev() {
        let name_off = fb.create_string(name);
        // FloatingPoint { precision = DOUBLE (2) }
        let mut fp_tbl = fb.start_table(1);
        fb.add_field_i16(&mut fp_tbl, 0, 2);
        let fp_off = fb.end_table(fp_tbl);

        // Field { name: 0, nullable: 1, type_type: 2 (=3 FloatingPoint), type: 3 }
        let mut fld = fb.start_table(4);
        fb.add_field_offset(&mut fld, 0, name_off);
        fb.add_field_u8(&mut fld, 1, 1);
        fb.add_field_u8(&mut fld, 2, 3);
        fb.add_field_offset(&mut fld, 3, fp_off);
        field_offs.push(fb.end_table(fld));
    }
    field_offs.reverse();
    let fields_vec = fb.create_offset_vector(&field_offs);

    let mut schema = fb.start_table(2);
    fb.add_field_i16(&mut schema, 0, 0); // Little endian
    fb.add_field_offset(&mut schema, 1, fields_vec);
    let schema_off = fb.end_table(schema);

    // Message { version: 0 (=V5=4), header_type: 1 (=Schema=1), header: 2, bodyLength: 3 (=0) }
    let mut msg = fb.start_table(4);
    fb.add_field_i16(&mut msg, 0, 4);
    fb.add_field_u8(&mut msg, 1, 1);
    fb.add_field_offset(&mut msg, 2, schema_off);
    fb.add_field_i64(&mut msg, 3, 0);
    let msg_off = fb.end_table(msg);
    fb.finish(msg_off)
}

fn build_arrow_batch_msg(
    n_rows: usize,
    n_cols: usize,
    buf_len_per_col: usize,
    body_len: usize,
) -> Vec<u8> {
    let mut fb = FbBuilder::new();

    // RecordBatch.buffers: 2 Buffer structs per col (validity len 0, data len buf_len_per_col)
    fb.align(8);
    let mut offset = (n_cols * buf_len_per_col) as i64;
    for _ in (0..n_cols).rev() {
        offset -= buf_len_per_col as i64;
        // data Buffer
        fb.push_i64(buf_len_per_col as i64);
        fb.push_i64(offset);
        // validity Buffer (empty)
        fb.push_i64(0);
        fb.push_i64(offset);
    }
    fb.push_u32((n_cols * 2) as u32);
    let bufs_vec = fb.offset();

    // RecordBatch.nodes: 1 FieldNode struct per col { length: i64, null_count: i64 }
    fb.align(8);
    for _ in 0..n_cols {
        fb.push_i64(0);
        fb.push_i64(n_rows as i64);
    }
    fb.push_u32(n_cols as u32);
    let nodes_vec = fb.offset();

    let mut rb = fb.start_table(3);
    fb.add_field_i64(&mut rb, 0, n_rows as i64);
    fb.add_field_offset(&mut rb, 1, nodes_vec);
    fb.add_field_offset(&mut rb, 2, bufs_vec);
    let rb_off = fb.end_table(rb);

    let mut msg = fb.start_table(4);
    fb.add_field_i16(&mut msg, 0, 4);
    fb.add_field_u8(&mut msg, 1, 3); // RecordBatch
    fb.add_field_offset(&mut msg, 2, rb_off);
    fb.add_field_i64(&mut msg, 3, body_len as i64);
    let msg_off = fb.end_table(msg);
    fb.finish(msg_off)
}

fn build_arrow_footer(
    col_names: &[String],
    batch_offset: usize,
    batch_meta_len: usize,
    batch_body_len: usize,
) -> Vec<u8> {
    let mut fb = FbBuilder::new();
    let mut field_offs = Vec::with_capacity(col_names.len());
    for name in col_names.iter().rev() {
        let name_off = fb.create_string(name);
        let mut fp_tbl = fb.start_table(1);
        fb.add_field_i16(&mut fp_tbl, 0, 2);
        let fp_off = fb.end_table(fp_tbl);

        let mut fld = fb.start_table(4);
        fb.add_field_offset(&mut fld, 0, name_off);
        fb.add_field_u8(&mut fld, 1, 1);
        fb.add_field_u8(&mut fld, 2, 3);
        fb.add_field_offset(&mut fld, 3, fp_off);
        field_offs.push(fb.end_table(fld));
    }
    field_offs.reverse();
    let fields_vec = fb.create_offset_vector(&field_offs);

    let mut schema = fb.start_table(2);
    fb.add_field_i16(&mut schema, 0, 0);
    fb.add_field_offset(&mut schema, 1, fields_vec);
    let schema_off = fb.end_table(schema);

    // Block struct { offset: i64, metaDataLength: i32, _pad: i32, bodyLength: i64 } = 24 bytes
    fb.align(8);
    fb.push_i64(batch_body_len as i64);
    fb.push_i32(0);
    fb.push_i32(batch_meta_len as i32);
    fb.push_i64(batch_offset as i64);
    fb.push_u32(1);
    let batches_vec = fb.offset();

    // Footer { version: 0 (=4), schema: 1, dictionaries: 2, recordBatches: 3 }
    let mut footer = fb.start_table(4);
    fb.add_field_i16(&mut footer, 0, 4);
    fb.add_field_offset(&mut footer, 1, schema_off);
    fb.add_field_offset(&mut footer, 3, batches_vec);
    let footer_off = fb.end_table(footer);
    fb.finish(footer_off)
}

fn push_encapsulated_msg(out: &mut Vec<u8>, meta: &[u8], body: &[u8]) {
    out.extend_from_slice(&(-1i32).to_le_bytes());
    out.extend_from_slice(&(meta.len() as i32).to_le_bytes());
    out.extend_from_slice(meta);
    while !out.len().is_multiple_of(8) {
        out.push(0);
    }
    out.extend_from_slice(body);
    while !out.len().is_multiple_of(8) {
        out.push(0);
    }
}

fn write_arrow_ipc_f64(table: &ColumnTable) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(b"ARROW1\0\0");

    let schema_meta = build_arrow_schema_msg(&table.column_names);
    push_encapsulated_msg(&mut out, &schema_meta, &[]);

    let batch_offset = out.len();
    let raw_col_bytes = table.n_rows * 8;
    let padded_col_bytes = (raw_col_bytes + 7) & !7;
    let body_len = padded_col_bytes * table.column_names.len();
    let mut body = vec![0u8; body_len];
    for (c_idx, name) in table.column_names.iter().enumerate() {
        let col = table.column(name)?;
        let base = c_idx * padded_col_bytes;
        for (r, &v) in col.iter().enumerate() {
            let b = v.to_le_bytes();
            body[base + r * 8..base + r * 8 + 8].copy_from_slice(&b);
        }
    }
    let batch_meta = build_arrow_batch_msg(
        table.n_rows,
        table.column_names.len(),
        padded_col_bytes,
        body_len,
    );
    let batch_meta_padded_len = 8 + ((batch_meta.len() + 7) & !7);
    push_encapsulated_msg(&mut out, &batch_meta, &body);

    // EOS marker
    out.extend_from_slice(&(-1i32).to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());

    let footer = build_arrow_footer(
        &table.column_names,
        batch_offset,
        batch_meta_padded_len,
        body_len,
    );
    out.extend_from_slice(&footer);
    out.extend_from_slice(&(footer.len() as i32).to_le_bytes());
    out.extend_from_slice(b"ARROW1");
    Ok(out)
}

// ============================================================================
// Pure-Rust Minimal Parquet Reader (Thrift Compact Protocol + PLAIN/RLE + DEFLATE)
// ============================================================================

struct ThriftReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ThriftReader<'a> {
    fn new(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }

    fn read_u8(&mut self) -> Result<u8> {
        let b =
            self.buf.get(self.pos).copied().ok_or_else(|| {
                CausalForestError::IoError("unexpected EOF in Thrift".to_string())
            })?;
        self.pos += 1;
        Ok(b)
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut res = 0u64;
        let mut shift = 0u32;
        loop {
            if shift >= 64 {
                return Err(CausalForestError::IoError(
                    "Thrift varint overflow".to_string(),
                ));
            }
            let b = self.read_u8()?;
            if shift == 63 && (b & 0xFE) != 0 {
                return Err(CausalForestError::IoError(
                    "Thrift varint exceeds 64 bits".to_string(),
                ));
            }
            res |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(res);
            }
            shift += 7;
        }
    }

    fn read_zigzag_i32(&mut self) -> Result<i32> {
        let v = self.read_varint()? as u32;
        Ok(((v >> 1) as i32) ^ -((v & 1) as i32))
    }

    fn read_zigzag_i64(&mut self) -> Result<i64> {
        let v = self.read_varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }

    fn read_binary(&mut self) -> Result<&'a [u8]> {
        let len = usize::try_from(self.read_varint()?)
            .map_err(|_| CausalForestError::IoError("Thrift binary length overflow".to_string()))?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| CausalForestError::IoError("Thrift binary end overflow".to_string()))?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| CausalForestError::IoError("truncated Thrift binary".to_string()))?;
        self.pos = end;
        Ok(s)
    }

    fn read_list_header(&mut self) -> Result<(u8, usize)> {
        let b = self.read_u8()?;
        let elem_type = b & 0x0F;
        let len_nibble = (b >> 4) & 0x0F;
        let len = if len_nibble == 15 {
            self.read_varint()? as usize
        } else {
            len_nibble as usize
        };
        Ok((elem_type, len))
    }

    fn read_field_header(&mut self, last_field_id: &mut i16) -> Result<Option<(i16, u8)>> {
        let b = self.read_u8()?;
        if b == 0 {
            return Ok(None);
        }
        let delta = (b >> 4) & 0x0F;
        let ftype = b & 0x0F;
        let field_id = if delta == 0 {
            self.read_zigzag_i32()? as i16
        } else {
            *last_field_id + delta as i16
        };
        *last_field_id = field_id;
        Ok(Some((field_id, ftype)))
    }

    fn skip_field(&mut self, ftype: u8) -> Result<()> {
        match ftype {
            1 | 2 => Ok(()),
            3 => {
                let _ = self.read_u8()?;
                Ok(())
            }
            4..=6 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            7 => {
                self.pos = self
                    .pos
                    .checked_add(8)
                    .filter(|&p| p <= self.buf.len())
                    .ok_or_else(|| {
                        CausalForestError::IoError("truncated Thrift double".to_string())
                    })?;
                Ok(())
            }
            8 => {
                let _ = self.read_binary()?;
                Ok(())
            }
            9 | 10 => {
                let (et, len) = self.read_list_header()?;
                for _ in 0..len {
                    self.skip_list_elem(et)?;
                }
                Ok(())
            }
            11 => {
                let len = self.read_varint()? as usize;
                if len > 0 {
                    let kv = self.read_u8()?;
                    let kt = (kv >> 4) & 0x0F;
                    let vt = kv & 0x0F;
                    for _ in 0..len {
                        self.skip_list_elem(kt)?;
                        self.skip_list_elem(vt)?;
                    }
                }
                Ok(())
            }
            12 => {
                let mut last = 0i16;
                while let Some((_, ft)) = self.read_field_header(&mut last)? {
                    self.skip_field(ft)?;
                }
                Ok(())
            }
            other => Err(CausalForestError::IoError(format!(
                "unknown Thrift compact type {other}"
            ))),
        }
    }

    fn skip_list_elem(&mut self, compact_elem_type: u8) -> Result<()> {
        match compact_elem_type {
            2 => {
                let _ = self.read_u8()?;
                Ok(())
            }
            other => self.skip_field(other),
        }
    }
}

#[derive(Debug, Clone)]
struct ParquetColChunkMeta {
    phys_type: i32,
    codec: i32,
    num_values: usize,
    data_page_offset: usize,
    dictionary_page_offset: Option<usize>,
    total_compressed_size: usize,
}

type ParquetMetaTuple = (usize, Vec<(String, i32)>, Vec<Vec<ParquetColChunkMeta>>);

fn parse_nonneg_i64(val: i64, field: &str) -> Result<usize> {
    if val < 0 {
        return Err(CausalForestError::IoError(format!(
            "negative Parquet {field}: {val}"
        )));
    }
    usize::try_from(val)
        .map_err(|_| CausalForestError::IoError(format!("Parquet {field} overflow: {val}")))
}

fn parse_nonneg_i32(val: i32, field: &str) -> Result<usize> {
    if val < 0 {
        return Err(CausalForestError::IoError(format!(
            "negative Parquet {field}: {val}"
        )));
    }
    Ok(val as usize)
}

fn parse_parquet_metadata(buf: &[u8]) -> Result<ParquetMetaTuple> {
    let footer_len = read_u32(buf, buf.len() - 8)? as usize;
    let footer_end = buf
        .len()
        .checked_sub(8)
        .ok_or_else(|| CausalForestError::IoError("invalid Parquet file size".to_string()))?;
    let footer_start = footer_end
        .checked_sub(footer_len)
        .ok_or_else(|| CausalForestError::IoError("invalid Parquet footer length".to_string()))?;
    let mut tr = ThriftReader::new(buf, footer_start);
    let mut last = 0i16;
    let mut schema_leaves: Vec<(String, i32)> = Vec::new();
    let mut num_rows = 0usize;
    let mut row_groups: Vec<Vec<ParquetColChunkMeta>> = Vec::new();

    while let Some((fid, ftype)) = tr.read_field_header(&mut last)? {
        match fid {
            2 => {
                // schema: list<SchemaElement>
                let (_, len) = tr.read_list_header()?;
                if len > buf.len().saturating_sub(tr.pos) {
                    return Err(CausalForestError::IoError(
                        "Parquet schema list exceeds remaining bytes".to_string(),
                    ));
                }
                for _ in 0..len {
                    let mut slast = 0i16;
                    let mut ptype: Option<i32> = None;
                    let mut name = String::new();
                    let mut num_children = 0i32;
                    while let Some((sfid, sft)) = tr.read_field_header(&mut slast)? {
                        match sfid {
                            1 => ptype = Some(tr.read_zigzag_i32()?),
                            4 => {
                                let b = tr.read_binary()?;
                                name = String::from_utf8_lossy(b).to_string();
                            }
                            5 => num_children = tr.read_zigzag_i32()?,
                            _ => tr.skip_field(sft)?,
                        }
                    }
                    if num_children == 0 {
                        if let Some(pt) = ptype {
                            schema_leaves.push((name, pt));
                        }
                    }
                }
            }
            3 => num_rows = parse_nonneg_i64(tr.read_zigzag_i64()?, "num_rows")?,
            4 => {
                // row_groups: list<RowGroup>
                let (_, n_rg) = tr.read_list_header()?;
                if n_rg > buf.len().saturating_sub(tr.pos) {
                    return Err(CausalForestError::IoError(
                        "Parquet row_groups list exceeds remaining bytes".to_string(),
                    ));
                }
                for _ in 0..n_rg {
                    let mut rlast = 0i16;
                    let mut rg_cols = Vec::new();
                    while let Some((rfid, rft)) = tr.read_field_header(&mut rlast)? {
                        if rfid == 1 {
                            let (_, n_cols) = tr.read_list_header()?;
                            if n_cols > buf.len().saturating_sub(tr.pos) {
                                return Err(CausalForestError::IoError(
                                    "Parquet columns list exceeds remaining bytes".to_string(),
                                ));
                            }
                            for _ in 0..n_cols {
                                let mut clast = 0i16;
                                let mut chunk_meta: Option<ParquetColChunkMeta> = None;
                                while let Some((cfid, cft)) = tr.read_field_header(&mut clast)? {
                                    if cfid == 3 {
                                        chunk_meta = Some(parse_column_metadata(&mut tr)?);
                                    } else {
                                        tr.skip_field(cft)?;
                                    }
                                }
                                if let Some(cm) = chunk_meta {
                                    rg_cols.push(cm);
                                }
                            }
                        } else {
                            tr.skip_field(rft)?;
                        }
                    }
                    row_groups.push(rg_cols);
                }
            }
            _ => tr.skip_field(ftype)?,
        }
    }
    Ok((num_rows, schema_leaves, row_groups))
}

fn parse_column_metadata(tr: &mut ThriftReader<'_>) -> Result<ParquetColChunkMeta> {
    let mut last = 0i16;
    let mut phys_type = 5i32;
    let mut codec = 0i32;
    let mut num_values = 0usize;
    let mut total_compressed_size = 0usize;
    let mut data_page_offset = 0usize;
    let mut dictionary_page_offset = None;

    while let Some((fid, ftype)) = tr.read_field_header(&mut last)? {
        match fid {
            1 => phys_type = tr.read_zigzag_i32()?,
            4 => codec = tr.read_zigzag_i32()?,
            5 => num_values = parse_nonneg_i64(tr.read_zigzag_i64()?, "num_values")?,
            7 => {
                total_compressed_size =
                    parse_nonneg_i64(tr.read_zigzag_i64()?, "total_compressed_size")?
            }
            9 => data_page_offset = parse_nonneg_i64(tr.read_zigzag_i64()?, "data_page_offset")?,
            11 => {
                dictionary_page_offset = Some(parse_nonneg_i64(
                    tr.read_zigzag_i64()?,
                    "dictionary_page_offset",
                )?)
            }
            _ => tr.skip_field(ftype)?,
        }
    }
    Ok(ParquetColChunkMeta {
        phys_type,
        codec,
        num_values,
        data_page_offset,
        dictionary_page_offset,
        total_compressed_size,
    })
}

fn decompress_parquet_page(codec: i32, raw: &[u8], uncompressed_size: usize) -> Result<Vec<u8>> {
    if uncompressed_size > MAX_PAGE_BYTES {
        return Err(CausalForestError::IoError(format!(
            "Parquet uncompressed page size {uncompressed_size} exceeds limit {MAX_PAGE_BYTES}"
        )));
    }
    match codec {
        0 => Ok(raw.to_vec()),
        2 => inflate_gzip(raw, uncompressed_size),
        other => Err(CausalForestError::IoError(format!(
            "unsupported Parquet compression codec {other} (supported: UNCOMPRESSED=0, GZIP=2)"
        ))),
    }
}

fn read_parquet(bytes: &[u8]) -> Result<ColumnTable> {
    if bytes.len() < 12 || !bytes.starts_with(b"PAR1") || !bytes.ends_with(b"PAR1") {
        return Err(CausalForestError::IoError(
            "invalid Parquet magic header/footer".to_string(),
        ));
    }
    let (num_rows, schema, row_groups) = parse_parquet_metadata(bytes)?;
    if schema.is_empty() {
        return Err(CausalForestError::IoError(
            "Parquet file has zero leaf columns".to_string(),
        ));
    }
    let init_cap = num_rows.min(MAX_INIT_CAP);
    let mut columns: Vec<Vec<f64>> = vec![Vec::with_capacity(init_cap); schema.len()];

    for rg in &row_groups {
        if rg.len() != schema.len() {
            return Err(CausalForestError::DimensionMismatch(
                "Parquet RowGroup column count mismatch".to_string(),
            ));
        }
        for (col_idx, cm) in rg.iter().enumerate() {
            let mut dict: Option<Vec<f64>> = None;
            let start = cm.dictionary_page_offset.unwrap_or(cm.data_page_offset);
            let max_end = bytes.len().saturating_sub(8);
            if start > max_end {
                return Err(CausalForestError::IoError(
                    "Parquet page offset out of bounds".to_string(),
                ));
            }
            let end = start
                .checked_add(cm.total_compressed_size)
                .ok_or_else(|| {
                    CausalForestError::IoError("Parquet chunk end overflow".to_string())
                })?
                .min(max_end);
            let mut pos = start;
            let mut values_read = 0usize;

            while values_read < cm.num_values && pos < end {
                let mut tr = ThriftReader::new(bytes, pos);
                let mut last = 0i16;
                let mut page_type = 0i32;
                let mut uncomp_sz = 0usize;
                let mut comp_sz = 0usize;
                let mut page_n_vals = 0usize;
                let mut encoding = 0i32;

                while let Some((fid, ftype)) = tr.read_field_header(&mut last)? {
                    match fid {
                        1 => page_type = tr.read_zigzag_i32()?,
                        2 => {
                            uncomp_sz =
                                parse_nonneg_i32(tr.read_zigzag_i32()?, "uncompressed_page_size")?
                        }
                        3 => {
                            comp_sz =
                                parse_nonneg_i32(tr.read_zigzag_i32()?, "compressed_page_size")?
                        }
                        5 => {
                            // DataPageHeader
                            let mut dlast = 0i16;
                            while let Some((dfid, dft)) = tr.read_field_header(&mut dlast)? {
                                match dfid {
                                    1 => {
                                        page_n_vals =
                                            parse_nonneg_i32(tr.read_zigzag_i32()?, "num_values")?
                                    }
                                    2 => encoding = tr.read_zigzag_i32()?,
                                    _ => tr.skip_field(dft)?,
                                }
                            }
                        }
                        7 => {
                            // DictionaryPageHeader
                            let mut dlast = 0i16;
                            while let Some((dfid, dft)) = tr.read_field_header(&mut dlast)? {
                                if dfid == 1 {
                                    page_n_vals =
                                        parse_nonneg_i32(tr.read_zigzag_i32()?, "dict_num_values")?;
                                } else {
                                    tr.skip_field(dft)?;
                                }
                            }
                        }
                        _ => tr.skip_field(ftype)?,
                    }
                }
                let payload_end = tr.pos.checked_add(comp_sz).ok_or_else(|| {
                    CausalForestError::IoError("Parquet page size overflow".to_string())
                })?;
                let payload = bytes.get(tr.pos..payload_end).ok_or_else(|| {
                    CausalForestError::IoError("truncated Parquet page payload".to_string())
                })?;
                pos = payload_end;
                let raw = decompress_parquet_page(cm.codec, payload, uncomp_sz)?;

                if page_type == 2 {
                    dict = Some(decode_parquet_plain(cm.phys_type, &raw, page_n_vals)?);
                } else if page_type == 0 {
                    // Note: optional repetition/definition levels if nullable; assume flat non-null or strip 4-byte def-level prefix if RLE
                    let vals = if encoding == 0 {
                        // PLAIN (check if exact size matches; if larger, strip 4-byte definition-level length prefix)
                        let elem_sz = parquet_phys_size(cm.phys_type)?;
                        let expected = page_n_vals * elem_sz;
                        let data_slice = if raw.len() > expected && raw.len() >= 4 {
                            let dl_len = read_u32(&raw, 0)? as usize;
                            raw.get(4 + dl_len..).unwrap_or(&raw)
                        } else {
                            &raw
                        };
                        decode_parquet_plain(cm.phys_type, data_slice, page_n_vals)?
                    } else if encoding == 2 || encoding == 8 {
                        // PLAIN_DICTIONARY (2) or RLE_DICTIONARY (8)
                        let d = dict.as_ref().ok_or_else(|| {
                            CausalForestError::IoError(
                                "Parquet dictionary page missing before dictionary-encoded page"
                                    .to_string(),
                            )
                        })?;
                        decode_parquet_rle_dict(&raw, page_n_vals, d)?
                    } else {
                        return Err(CausalForestError::IoError(format!(
                            "unsupported Parquet page encoding {encoding}"
                        )));
                    };
                    columns[col_idx].extend_from_slice(&vals);
                    values_read += vals.len();
                }
            }
        }
    }

    let pairs: Vec<(String, Vec<f64>)> = schema
        .into_iter()
        .zip(columns)
        .map(|((name, _), col)| (name, col))
        .collect();
    ColumnTable::from_pairs(pairs)
}

fn parquet_phys_size(phys_type: i32) -> Result<usize> {
    match phys_type {
        1 | 4 => Ok(4),
        2 | 5 => Ok(8),
        _ => Err(CausalForestError::IoError(format!(
            "unsupported Parquet physical type {phys_type}"
        ))),
    }
}

fn decode_parquet_plain(phys_type: i32, raw: &[u8], n: usize) -> Result<Vec<f64>> {
    let elem_sz = parquet_phys_size(phys_type)?;
    let req_bytes = n
        .checked_mul(elem_sz)
        .ok_or_else(|| CausalForestError::IoError("Parquet PLAIN size overflow".to_string()))?;
    if req_bytes > raw.len() {
        return Err(CausalForestError::IoError(
            "truncated Parquet PLAIN page payload".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(n);
    match phys_type {
        1 => {
            for i in 0..n {
                let s = raw.get(i * 4..i * 4 + 4).ok_or_else(|| {
                    CausalForestError::IoError("truncated Parquet INT32".to_string())
                })?;
                out.push(i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64);
            }
        }
        2 => {
            for i in 0..n {
                let s = raw.get(i * 8..i * 8 + 8).ok_or_else(|| {
                    CausalForestError::IoError("truncated Parquet INT64".to_string())
                })?;
                out.push(
                    i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f64,
                );
            }
        }
        4 => {
            for i in 0..n {
                let s = raw.get(i * 4..i * 4 + 4).ok_or_else(|| {
                    CausalForestError::IoError("truncated Parquet FLOAT".to_string())
                })?;
                out.push(f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64);
            }
        }
        5 => {
            for i in 0..n {
                let s = raw.get(i * 8..i * 8 + 8).ok_or_else(|| {
                    CausalForestError::IoError("truncated Parquet DOUBLE".to_string())
                })?;
                out.push(f64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]));
            }
        }
        other => {
            return Err(CausalForestError::IoError(format!(
                "unsupported Parquet physical type {other}"
            )))
        }
    }
    Ok(out)
}

fn decode_parquet_rle_dict(raw: &[u8], n: usize, dict: &[f64]) -> Result<Vec<f64>> {
    if raw.is_empty() || n == 0 {
        return Ok(Vec::new());
    }
    if n > MAX_PAGE_VALUES {
        return Err(CausalForestError::IoError(format!(
            "Parquet page value count {n} exceeds limit {MAX_PAGE_VALUES}"
        )));
    }
    if dict.is_empty() {
        return Err(CausalForestError::IoError(
            "Parquet dictionary is empty".to_string(),
        ));
    }
    let bit_width = raw[0] as usize;
    if bit_width > 32 {
        return Err(CausalForestError::IoError(format!(
            "Parquet RLE bit_width {bit_width} exceeds 32"
        )));
    }
    let mut pos = 1usize;
    let mut indices = Vec::with_capacity(n.min(MAX_INIT_CAP));
    while indices.len() < n && pos < raw.len() {
        // Unsigned varint header
        let mut header = 0u64;
        let mut shift = 0u32;
        loop {
            if shift >= 64 {
                return Err(CausalForestError::IoError(
                    "Parquet RLE header varint overflow".to_string(),
                ));
            }
            let b = raw
                .get(pos)
                .copied()
                .ok_or_else(|| CausalForestError::IoError("truncated RLE header".to_string()))?;
            pos += 1;
            if shift == 63 && (b & 0xFE) != 0 {
                return Err(CausalForestError::IoError(
                    "Parquet RLE header varint exceeds 64 bits".to_string(),
                ));
            }
            header |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        if header & 1 == 1 {
            // Bit-packed run of (header >> 1) * 8 values
            let groups = usize::try_from(header >> 1).map_err(|_| {
                CausalForestError::IoError("Parquet RLE groups overflow".to_string())
            })?;
            let total_values = groups.checked_mul(8).ok_or_else(|| {
                CausalForestError::IoError("Parquet RLE run length overflow".to_string())
            })?;
            let total_bits = total_values.checked_mul(bit_width).ok_or_else(|| {
                CausalForestError::IoError("Parquet RLE bit length overflow".to_string())
            })?;
            let byte_len = total_bits.div_ceil(8);
            let run_end = pos.checked_add(byte_len).ok_or_else(|| {
                CausalForestError::IoError("Parquet RLE byte offset overflow".to_string())
            })?;
            let run_bytes = raw
                .get(pos..run_end)
                .ok_or_else(|| CausalForestError::IoError("truncated bitpacked RLE".to_string()))?;
            pos = run_end;
            let mut bit_off = 0usize;
            for _ in 0..total_values {
                if indices.len() == n {
                    break;
                }
                let mut val = 0u64;
                for b_idx in 0..bit_width {
                    let byte = run_bytes[(bit_off + b_idx) / 8];
                    let bit = (byte >> ((bit_off + b_idx) % 8)) & 1;
                    val |= (bit as u64) << b_idx;
                }
                bit_off += bit_width;
                indices.push(val as usize);
            }
        } else {
            let count = usize::try_from(header >> 1).map_err(|_| {
                CausalForestError::IoError("Parquet RLE repeat count overflow".to_string())
            })?;
            let byte_width = bit_width.div_ceil(8);
            let val_end = pos.checked_add(byte_width).ok_or_else(|| {
                CausalForestError::IoError("Parquet RLE repeat offset overflow".to_string())
            })?;
            let val_bytes = raw
                .get(pos..val_end)
                .ok_or_else(|| CausalForestError::IoError("truncated RLE repeat".to_string()))?;
            pos = val_end;
            let mut val = 0u64;
            for (i, &b) in val_bytes.iter().enumerate() {
                val |= (b as u64) << (8 * i);
            }
            let take = count.min(n - indices.len());
            indices.extend(std::iter::repeat_n(val as usize, take));
        }
    }
    let mut out = Vec::with_capacity(indices.len());
    for idx in indices {
        let v = dict.get(idx).copied().ok_or_else(|| {
            CausalForestError::IoError(format!("Parquet dictionary index {idx} out of bounds"))
        })?;
        out.push(v);
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust RFC 1952 (Gzip) + RFC 1951 (DEFLATE) Inflate for Compressed Pages
// ============================================================================

fn inflate_gzip(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    if input.len() < 18 || input[0] != 0x1F || input[1] != 0x8B || input[2] != 8 {
        return Err(CausalForestError::IoError(
            "invalid Gzip header".to_string(),
        ));
    }
    let flg = input[3];
    let mut pos = 10usize;
    if flg & 4 != 0 {
        let xlen = read_u16(input, pos)? as usize;
        pos += 2 + xlen;
    }
    if flg & 8 != 0 {
        while pos < input.len() && input[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if flg & 16 != 0 {
        while pos < input.len() && input[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if flg & 2 != 0 {
        pos += 2;
    }
    if pos >= input.len() {
        return Err(CausalForestError::IoError(
            "truncated Gzip stream".to_string(),
        ));
    }
    inflate_deflate(&input[pos..input.len().saturating_sub(8)], expected_len)
}

struct BitStream<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitStream<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    fn read_bits(&mut self, n: usize) -> Result<u32> {
        let mut out = 0u32;
        for i in 0..n {
            let byte_idx = self.bit_pos / 8;
            let b = self.bytes.get(byte_idx).copied().ok_or_else(|| {
                CausalForestError::IoError("unexpected EOF in DEFLATE stream".to_string())
            })?;
            let bit = (b >> (self.bit_pos % 8)) & 1;
            out |= (bit as u32) << i;
            self.bit_pos += 1;
        }
        Ok(out)
    }

    fn align_byte(&mut self) {
        let rem = self.bit_pos % 8;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }

    fn read_aligned_u16(&mut self) -> Result<u16> {
        self.align_byte();
        let idx = self.bit_pos / 8;
        let v = read_u16(self.bytes, idx)?;
        self.bit_pos += 16;
        Ok(v)
    }

    fn read_aligned_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        self.align_byte();
        let idx = self.bit_pos / 8;
        let end = idx.checked_add(n).ok_or_else(|| {
            CausalForestError::IoError("stored DEFLATE length overflow".to_string())
        })?;
        let s = self.bytes.get(idx..end).ok_or_else(|| {
            CausalForestError::IoError("truncated stored DEFLATE block".to_string())
        })?;
        self.bit_pos = end * 8;
        Ok(s)
    }
}

struct HuffTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err(CausalForestError::IoError(
                    "invalid Huffman code length".to_string(),
                ));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offs = [0u16; 16];
        for bits in 1..15 {
            offs[bits + 1] = offs[bits] + counts[bits];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                if idx >= symbols.len() {
                    return Err(CausalForestError::IoError(
                        "corrupt Huffman table".to_string(),
                    ));
                }
                symbols[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, bs: &mut BitStream<'_>) -> Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= bs.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return self
                    .symbols
                    .get((index + (code - first)) as usize)
                    .copied()
                    .ok_or_else(|| {
                        CausalForestError::IoError("invalid Huffman symbol".to_string())
                    });
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(CausalForestError::IoError(
            "Huffman code exceeded 15 bits".to_string(),
        ))
    }
}

fn inflate_deflate(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut bs = BitStream::new(input);
    let mut out = Vec::with_capacity(expected_len.min(MAX_INIT_CAP));

    loop {
        let bfinal = bs.read_bits(1)?;
        let btype = bs.read_bits(2)?;
        match btype {
            0 => {
                let len = bs.read_aligned_u16()?;
                let nlen = bs.read_aligned_u16()?;
                if len != !nlen {
                    return Err(CausalForestError::IoError(
                        "corrupt DEFLATE stored block length".to_string(),
                    ));
                }
                if out.len() + len as usize > MAX_PAGE_BYTES {
                    return Err(CausalForestError::IoError(
                        "DEFLATE output exceeds MAX_PAGE_BYTES".to_string(),
                    ));
                }
                out.extend_from_slice(bs.read_aligned_bytes(len as usize)?);
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    for v in &mut ll[0..=143] {
                        *v = 8;
                    }
                    for v in &mut ll[144..=255] {
                        *v = 9;
                    }
                    for v in &mut ll[256..=279] {
                        *v = 7;
                    }
                    for v in &mut ll[280..=287] {
                        *v = 8;
                    }
                    let dl = [5u8; 32];
                    (HuffTree::from_lengths(&ll)?, HuffTree::from_lengths(&dl)?)
                } else {
                    let hlit = bs.read_bits(5)? as usize + 257;
                    let hdist = bs.read_bits(5)? as usize + 1;
                    let hclen = bs.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = bs.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffTree::from_lengths(&cl_lens)?;
                    let mut all_lens = Vec::with_capacity(hlit + hdist);
                    while all_lens.len() < hlit + hdist {
                        let sym = cl_tree.decode(&mut bs)?;
                        match sym {
                            0..=15 => all_lens.push(sym as u8),
                            16 => {
                                let rep = bs.read_bits(2)? as usize + 3;
                                let prev = *all_lens.last().ok_or_else(|| {
                                    CausalForestError::IoError("invalid DEFLATE CL 16".to_string())
                                })?;
                                all_lens.extend(std::iter::repeat_n(prev, rep));
                            }
                            17 => {
                                let rep = bs.read_bits(3)? as usize + 3;
                                all_lens.extend(std::iter::repeat_n(0u8, rep));
                            }
                            18 => {
                                let rep = bs.read_bits(7)? as usize + 11;
                                all_lens.extend(std::iter::repeat_n(0u8, rep));
                            }
                            _ => {
                                return Err(CausalForestError::IoError(
                                    "invalid DEFLATE CL symbol".to_string(),
                                ))
                            }
                        }
                    }
                    if all_lens.len() > hlit + hdist {
                        return Err(CausalForestError::IoError(
                            "DEFLATE Huffman code lengths overflow table".to_string(),
                        ));
                    }
                    let (ll, dl) = all_lens.split_at(hlit);
                    (HuffTree::from_lengths(ll)?, HuffTree::from_lengths(dl)?)
                };

                loop {
                    let sym = lit_tree.decode(&mut bs)?;
                    if sym < 256 {
                        if out.len() >= MAX_PAGE_BYTES {
                            return Err(CausalForestError::IoError(
                                "DEFLATE output exceeds MAX_PAGE_BYTES".to_string(),
                            ));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let l_idx = (sym - 257) as usize;
                        if l_idx >= LEN_BASE.len() {
                            return Err(CausalForestError::IoError(
                                "invalid DEFLATE length symbol".to_string(),
                            ));
                        }
                        let length = LEN_BASE[l_idx] as usize
                            + bs.read_bits(LEN_EXTRA[l_idx] as usize)? as usize;
                        let d_sym = dist_tree.decode(&mut bs)? as usize;
                        if d_sym >= DIST_BASE.len() {
                            return Err(CausalForestError::IoError(
                                "invalid DEFLATE distance symbol".to_string(),
                            ));
                        }
                        let dist = DIST_BASE[d_sym] as usize
                            + bs.read_bits(DIST_EXTRA[d_sym] as usize)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(CausalForestError::IoError(
                                "invalid DEFLATE back-reference distance".to_string(),
                            ));
                        }
                        if out.len() + length > MAX_PAGE_BYTES {
                            return Err(CausalForestError::IoError(
                                "DEFLATE output exceeds MAX_PAGE_BYTES".to_string(),
                            ));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => {
                return Err(CausalForestError::IoError(
                    "reserved DEFLATE block type 3".to_string(),
                ))
            }
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}
