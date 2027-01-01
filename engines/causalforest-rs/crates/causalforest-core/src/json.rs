//! Minimal zero-dependency JSON parser and serializer.

use crate::error::{CausalForestError, Result};
use std::collections::BTreeMap;

/// Dynamic JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number stored as `f64`.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic key ordering.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document string into [`JsonValue`].
    pub fn parse(input: &str) -> Result<Self> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(CausalForestError::JsonParseError(format!(
                "trailing characters at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    /// Serializes this value into compact or pretty JSON text.
    pub fn to_json_string(&self, pretty: bool) -> String {
        let mut out = String::new();
        self.write_to(&mut out, pretty, 0);
        out
    }

    fn write_to(&self, out: &mut String, pretty: bool, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if x.is_finite() {
                    if *x == 0.0 {
                        out.push('0');
                    } else {
                        out.push_str(&format!("{x}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(s, out),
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
                    item.write_to(out, pretty, indent + 2);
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
                    write_escaped_str(k, out);
                    out.push(':');
                    if pretty {
                        out.push(' ');
                    }
                    v.write_to(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push('}');
            }
        }
    }

    /// Returns object field if `self` is a JSON object.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(m) => m.get(key),
            _ => None,
        }
    }

    /// Extracts an `f64` if numeric.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(x) => Some(*x),
            _ => None,
        }
    }

    /// Extracts a `usize` if non-negative integer number.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(x) if x.is_finite() && *x >= 0.0 && (*x - x.round()).abs() < 1e-9 => {
                Some(x.round() as usize)
            }
            _ => None,
        }
    }

    /// Extracts an `i64` if integer number.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(x) if x.is_finite() && (*x - x.round()).abs() < 1e-9 => {
                Some(x.round() as i64)
            }
            _ => None,
        }
    }

    /// Extracts a `bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extracts a `&str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts an array slice.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    /// Extracts an object map reference.
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    /// Extracts a `Vec<f64>` from a JSON array of numbers.
    pub fn as_f64_vec(&self) -> Result<Vec<f64>> {
        let arr = self
            .as_array()
            .ok_or_else(|| CausalForestError::JsonParseError("expected JSON array".to_string()))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let num = v.as_f64().ok_or_else(|| {
                CausalForestError::JsonParseError(format!("expected number at index {i}"))
            })?;
            out.push(num);
        }
        Ok(out)
    }

    /// Extracts a `Vec<usize>` from a JSON array of integers.
    pub fn as_usize_vec(&self) -> Result<Vec<usize>> {
        let arr = self
            .as_array()
            .ok_or_else(|| CausalForestError::JsonParseError("expected JSON array".to_string()))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let num = v.as_usize().ok_or_else(|| {
                CausalForestError::JsonParseError(format!(
                    "expected non-negative integer at index {i}"
                ))
            })?;
            out.push(num);
        }
        Ok(out)
    }

    /// Extracts a `Vec<i64>` from a JSON array of integers.
    pub fn as_i64_vec(&self) -> Result<Vec<i64>> {
        let arr = self
            .as_array()
            .ok_or_else(|| CausalForestError::JsonParseError("expected JSON array".to_string()))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let num = v.as_i64().ok_or_else(|| {
                CausalForestError::JsonParseError(format!("expected integer at index {i}"))
            })?;
            out.push(num);
        }
        Ok(out)
    }

    /// Extracts a `Vec<Vec<f64>>` from a JSON 2D array of numbers.
    pub fn as_f64_matrix(&self) -> Result<Vec<Vec<f64>>> {
        let arr = self.as_array().ok_or_else(|| {
            CausalForestError::JsonParseError("expected 2D JSON array".to_string())
        })?;
        let mut out = Vec::with_capacity(arr.len());
        for row in arr {
            out.push(row.as_f64_vec()?);
        }
        Ok(out)
    }
}

fn push_indent(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Result<u8> {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| CausalForestError::JsonParseError("unexpected EOF".to_string()))?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| CausalForestError::JsonParseError("unexpected EOF".to_string()))?;
        match b {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(CausalForestError::JsonParseError(format!(
                "unexpected byte '{}' at {}",
                other as char, self.pos
            ))),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<()> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(CausalForestError::JsonParseError(format!(
                "expected literal at {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.next()? != b'"' {
            return Err(CausalForestError::JsonParseError(
                "expected '\"'".to_string(),
            ));
        }
        let mut s = String::new();
        loop {
            let b = self.next()?;
            match b {
                b'"' => return Ok(s),
                b'\\' => {
                    let esc = self.next()?;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'b' => s.push('\x08'),
                        b'f' => s.push('\x0c'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            let hex = self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
                                CausalForestError::JsonParseError(
                                    "truncated \\u escape".to_string(),
                                )
                            })?;
                            self.pos += 4;
                            let hex_str = std::str::from_utf8(hex).map_err(|_| {
                                CausalForestError::JsonParseError("invalid \\u utf8".to_string())
                            })?;
                            let code = u32::from_str_radix(hex_str, 16).map_err(|_| {
                                CausalForestError::JsonParseError("invalid \\u hex".to_string())
                            })?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                    self.pos += 2;
                                    let low_hex = self
                                        .bytes
                                        .get(self.pos..self.pos + 4)
                                        .ok_or_else(|| {
                                            CausalForestError::JsonParseError(
                                                "truncated surrogate pair".to_string(),
                                            )
                                        })?;
                                    self.pos += 4;
                                    let low_str = std::str::from_utf8(low_hex).map_err(|_| {
                                        CausalForestError::JsonParseError(
                                            "invalid surrogate".to_string(),
                                        )
                                    })?;
                                    let low = u32::from_str_radix(low_str, 16).map_err(|_| {
                                        CausalForestError::JsonParseError(
                                            "invalid surrogate hex".to_string(),
                                        )
                                    })?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err(CausalForestError::JsonParseError(
                                            "invalid low surrogate code unit".to_string(),
                                        ));
                                    }
                                    let cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                    let ch = char::from_u32(cp).ok_or_else(|| {
                                        CausalForestError::JsonParseError(
                                            "invalid codepoint".to_string(),
                                        )
                                    })?;
                                    s.push(ch);
                                } else {
                                    return Err(CausalForestError::JsonParseError(
                                        "unpaired high surrogate".to_string(),
                                    ));
                                }
                            } else {
                                let ch = char::from_u32(code).ok_or_else(|| {
                                    CausalForestError::JsonParseError(
                                        "invalid codepoint".to_string(),
                                    )
                                })?;
                                s.push(ch);
                            }
                        }
                        _ => {
                            return Err(CausalForestError::JsonParseError(format!(
                                "invalid escape \\{}",
                                esc as char
                            )))
                        }
                    }
                }
                _ if b < 0x80 => s.push(b as char),
                _ => {
                    let start = self.pos - 1;
                    let width = if b & 0xE0 == 0xC0 {
                        2
                    } else if b & 0xF0 == 0xE0 {
                        3
                    } else if b & 0xF8 == 0xF0 {
                        4
                    } else {
                        return Err(CausalForestError::JsonParseError(
                            "invalid utf-8 byte".to_string(),
                        ));
                    };
                    let end = start + width;
                    let slice = self.bytes.get(start..end).ok_or_else(|| {
                        CausalForestError::JsonParseError("truncated utf-8 sequence".to_string())
                    })?;
                    let chunk = std::str::from_utf8(slice).map_err(|_| {
                        CausalForestError::JsonParseError("invalid utf-8 sequence".to_string())
                    })?;
                    s.push_str(chunk);
                    self.pos = end;
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| CausalForestError::JsonParseError("invalid number utf-8".to_string()))?;
        let val: f64 = s
            .parse()
            .map_err(|_| CausalForestError::JsonParseError(format!("invalid number '{s}'")))?;
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.next()?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b']' => return Ok(JsonValue::Array(items)),
                other => {
                    return Err(CausalForestError::JsonParseError(format!(
                        "expected ',' or ']', got '{}'",
                        other as char
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.next()?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next()? != b':' {
                return Err(CausalForestError::JsonParseError(
                    "expected ':' after object key".to_string(),
                ));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b'}' => return Ok(JsonValue::Object(map)),
                other => {
                    return Err(CausalForestError::JsonParseError(format!(
                        "expected ',' or '}}', got '{}'",
                        other as char
                    )))
                }
            }
        }
    }
}
