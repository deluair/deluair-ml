//! Minimal zero-dependency JSON parser and serializer.

use crate::error::{PdslassoError, Result};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Minimal JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON exact integer.
    Int(i64),
    /// JSON finite number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic key order.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document string.
    pub fn parse(input: &str) -> Result<Self> {
        let mut parser = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        parser.skip_ws();
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(PdslassoError::ParseError(format!(
                "trailing characters at byte {}",
                parser.pos
            )));
        }
        Ok(val)
    }

    /// Returns object field if `self` is an `Object`.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Interprets value as `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Number(x) => Some(*x),
            _ => None,
        }
    }

    /// Interprets value as `i64` if exact integer.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Number(x) if x.is_finite() && x.fract() == 0.0 => Some(*x as i64),
            _ => None,
        }
    }

    /// Interprets value as `usize` if non-negative exact integer.
    pub fn as_usize(&self) -> Option<usize> {
        self.as_i64().and_then(|v| usize::try_from(v).ok())
    }

    /// Interprets value as `bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Interprets value as `&str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Interprets value as `&[JsonValue]`.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Interprets value as `&BTreeMap<String, JsonValue>`.
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Serializes JSON value cleanly.
    pub fn to_json_string(&self, pretty: bool) -> String {
        let mut out = String::new();
        self.write_json(&mut out, pretty, 0);
        out
    }

    fn write_json(&self, out: &mut String, pretty: bool, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Self::Number(x) => {
                if !x.is_finite() {
                    out.push_str("null");
                } else if *x == 0.0 {
                    out.push_str("0.0");
                } else {
                    let _ = write!(out, "{x}");
                }
            }
            Self::String(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            let _ = write!(out, "\\u{:04x}", c as u32);
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Self::Array(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    item.write_json(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    Self::String(k.clone()).write_json(out, false, 0);
                    out.push(':');
                    if pretty {
                        out.push(' ');
                    }
                    v.write_json(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_null(),
            Some(b't') | Some(b'f') => self.parse_bool(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(PdslassoError::ParseError(format!(
                "unexpected byte '{}' at {}",
                b as char, self.pos
            ))),
            None => Err(PdslassoError::ParseError(
                "unexpected end of JSON".to_string(),
            )),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(PdslassoError::ParseError(format!(
                "invalid literal at {}",
                self.pos
            )))
        }
    }

    fn parse_bool(&mut self) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(PdslassoError::ParseError(format!(
                "invalid boolean at {}",
                self.pos
            )))
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| PdslassoError::ParseError(e.to_string()))?;
        let val: f64 = s
            .parse()
            .map_err(|_| PdslassoError::ParseError(format!("invalid number '{s}'")))?;
        if !val.is_finite() {
            return Err(PdslassoError::ParseError(format!(
                "non-finite number '{s}'"
            )));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(PdslassoError::ParseError(format!(
                "expected '\"' at {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.bytes.get(self.pos).copied().ok_or_else(|| {
                        PdslassoError::ParseError("unterminated escape".to_string())
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(PdslassoError::ParseError(
                                    "invalid \\u escape".to_string(),
                                ));
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|e| PdslassoError::ParseError(e.to_string()))?;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| {
                                PdslassoError::ParseError("invalid hex in \\u".to_string())
                            })?;
                            self.pos += 4;
                            let ch = char::from_u32(code).ok_or_else(|| {
                                PdslassoError::ParseError("invalid unicode scalar".to_string())
                            })?;
                            out.push(ch);
                        }
                        other => {
                            return Err(PdslassoError::ParseError(format!(
                                "invalid escape '\\{}'",
                                other as char
                            )));
                        }
                    }
                }
                _ => {
                    let rest = &self.bytes[self.pos - 1..];
                    let s = std::str::from_utf8(rest)
                        .map_err(|e| PdslassoError::ParseError(e.to_string()))?;
                    let ch = s.chars().next().ok_or_else(|| {
                        PdslassoError::ParseError("unexpected EOF in string".to_string())
                    })?;
                    self.pos += ch.len_utf8() - 1;
                    out.push(ch);
                }
            }
        }
        Err(PdslassoError::ParseError("unterminated string".to_string()))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(PdslassoError::ParseError(format!(
                        "expected ',' or ']' at {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(PdslassoError::ParseError(format!(
                    "expected ':' at {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(PdslassoError::ParseError(format!(
                        "expected ',' or '}}' at {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

/// Extracts a required `Vec<f64>` from a JSON array.
pub fn json_f64_vec(val: &JsonValue, field: &str) -> Result<Vec<f64>> {
    let arr = val
        .as_array()
        .ok_or_else(|| PdslassoError::ParseError(format!("field '{field}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let x = item.as_f64().ok_or_else(|| {
            PdslassoError::ParseError(format!("field '{field}[{idx}]' must be a finite number"))
        })?;
        out.push(x);
    }
    Ok(out)
}

/// Extracts a required `Vec<usize>` from a JSON array of non-negative integers.
pub fn json_usize_vec(val: &JsonValue, field: &str) -> Result<Vec<usize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| PdslassoError::ParseError(format!("field '{field}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let x = item.as_usize().ok_or_else(|| {
            PdslassoError::ParseError(format!(
                "field '{field}[{idx}]' must be a non-negative integer"
            ))
        })?;
        out.push(x);
    }
    Ok(out)
}

/// Extracts a matrix (either row-major `[[f64; p]; n]` or column-major `cols`) into column-major `Vec<Vec<f64>>`.
pub fn json_matrix_rows_to_cols(val: &JsonValue, field: &str) -> Result<Vec<Vec<f64>>> {
    let rows = val
        .as_array()
        .ok_or_else(|| PdslassoError::ParseError(format!("field '{field}' must be a 2D array")))?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let first_row = rows[0]
        .as_array()
        .ok_or_else(|| PdslassoError::ParseError(format!("field '{field}[0]' must be an array")))?;
    let ncols = first_row.len();
    let nrows = rows.len();
    let mut cols = vec![Vec::with_capacity(nrows); ncols];
    for (r_idx, row_val) in rows.iter().enumerate() {
        let row = row_val.as_array().ok_or_else(|| {
            PdslassoError::ParseError(format!("field '{field}[{r_idx}]' must be an array"))
        })?;
        if row.len() != ncols {
            return Err(PdslassoError::DimensionMismatch {
                expected: ncols,
                got: row.len(),
                context: format!("{field}[{r_idx}]"),
            });
        }
        for (c_idx, item) in row.iter().enumerate() {
            let x = item.as_f64().ok_or_else(|| {
                PdslassoError::ParseError(format!(
                    "field '{field}[{r_idx}][{c_idx}]' must be a finite number"
                ))
            })?;
            cols[c_idx].push(x);
        }
    }
    Ok(cols)
}

/// Converts a slice of `f64` to a `JsonValue::Array`.
pub fn f64_slice_to_json(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().copied().map(JsonValue::Number).collect())
}

/// Converts a slice of `usize` to a `JsonValue::Array`.
pub fn usize_slice_to_json(vals: &[usize]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Int(v as i64)).collect())
}
