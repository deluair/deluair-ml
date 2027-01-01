//! Minimal, zero-dependency UTF-8 JSON parser and formatter for model specs and CLI output.

use crate::error::{HmcSmcError, HmcSmcResult};
use std::collections::BTreeMap;

/// Parsed JSON value tree.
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
    /// JSON object with deterministic sorted keys.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document string.
    pub fn parse(input: &str) -> HmcSmcResult<Self> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(HmcSmcError::ParseError(format!(
                "trailing JSON characters at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    /// Returns object field if `self` is `Object`.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Extracts `f64` value.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(x) => Some(*x),
            _ => None,
        }
    }

    /// Extracts `usize` value if non-negative finite integer-like number.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(x) if *x >= 0.0 && x.is_finite() => Some(*x as usize),
            _ => None,
        }
    }

    /// Extracts `bool` value.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extracts `&str` value.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts slice of `JsonValue`.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Extracts object map reference.
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> HmcSmcResult<JsonValue> {
        let ch = self
            .peek()
            .ok_or_else(|| HmcSmcError::ParseError("unexpected end of JSON".to_string()))?;
        match ch {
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
            _ => Err(HmcSmcError::ParseError(format!(
                "unexpected JSON token '{}' at {}",
                ch as char, self.pos
            ))),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> HmcSmcResult<()> {
        if self.bytes.len() - self.pos < lit.len()
            || &self.bytes[self.pos..self.pos + lit.len()] != lit
        {
            return Err(HmcSmcError::ParseError(format!(
                "invalid JSON literal at byte {}",
                self.pos
            )));
        }
        self.pos += lit.len();
        Ok(())
    }

    fn parse_hex4(&mut self) -> HmcSmcResult<u32> {
        if self.bytes.len() - self.pos < 4 {
            return Err(HmcSmcError::ParseError(
                "truncated \\u escape in JSON string".to_string(),
            ));
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| HmcSmcError::ParseError("invalid UTF-8 in \\u escape".to_string()))?;
        let code = u32::from_str_radix(s, 16)
            .map_err(|_| HmcSmcError::ParseError(format!("invalid hex escape '\\u{s}'")))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> HmcSmcResult<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(HmcSmcError::ParseError("expected '\"'".to_string()));
        }
        self.pos += 1;
        let mut raw_bytes: Vec<u8> = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return String::from_utf8(raw_bytes)
                    .map_err(|_| HmcSmcError::ParseError("invalid UTF-8 string".to_string()));
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(HmcSmcError::ParseError(
                        "unterminated string escape".to_string(),
                    ));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => raw_bytes.push(b'"'),
                    b'\\' => raw_bytes.push(b'\\'),
                    b'/' => raw_bytes.push(b'/'),
                    b'n' => raw_bytes.push(b'\n'),
                    b'r' => raw_bytes.push(b'\r'),
                    b't' => raw_bytes.push(b'\t'),
                    b'b' => raw_bytes.push(0x08),
                    b'f' => raw_bytes.push(0x0C),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = char::from_u32(code).ok_or_else(|| {
                            HmcSmcError::ParseError("invalid unicode scalar".to_string())
                        })?;
                        let mut buf = [0u8; 4];
                        raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                    _ => raw_bytes.push(esc),
                }
            } else {
                raw_bytes.push(b);
            }
        }
        Err(HmcSmcError::ParseError(
            "unterminated JSON string".to_string(),
        ))
    }

    fn parse_number(&mut self) -> HmcSmcResult<JsonValue> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| HmcSmcError::ParseError("invalid UTF-8 in number".to_string()))?;
        let val: f64 = s
            .parse()
            .map_err(|_| HmcSmcError::ParseError(format!("invalid JSON number '{s}'")))?;
        if !val.is_finite() {
            return Err(HmcSmcError::ParseError(format!(
                "non-finite JSON number '{s}'"
            )));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> HmcSmcResult<JsonValue> {
        self.pos += 1;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(HmcSmcError::ParseError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> HmcSmcResult<JsonValue> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(HmcSmcError::ParseError(format!(
                    "expected ':' after key '{key}'"
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(HmcSmcError::ParseError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }
}

/// Formats a `f64` cleanly for JSON output (mapping non-finite to `null` or `0.0`).
pub fn fmt_f64(v: f64) -> String {
    if !v.is_finite() {
        "null".to_string()
    } else {
        v.to_string()
    }
}

/// Escapes a Rust string as a JSON string literal.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let code = c as u32;
                out.push_str(&format!("\\u{code:04x}"));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
