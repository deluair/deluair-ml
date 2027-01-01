//! Minimal zero-dependency JSON parser and serializer for CLI data/model I/O.

use crate::error::{NutsError, Result};
use std::collections::BTreeMap;

/// Dynamic JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object preserving sorted keys.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document string.
    pub fn parse(input: &str) -> Result<Self> {
        let mut parser = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos < parser.bytes.len() {
            return Err(NutsError::JsonError(format!(
                "trailing characters at byte {}",
                parser.pos
            )));
        }
        Ok(val)
    }

    /// Returns object map reference if `self` is `JsonValue::Object`.
    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Ok(map),
            _ => Err(NutsError::JsonError("expected JSON object".to_string())),
        }
    }

    /// Returns string slice if `self` is `JsonValue::String`.
    pub fn as_str(&self) -> Result<&str> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            _ => Err(NutsError::JsonError("expected JSON string".to_string())),
        }
    }

    /// Returns `f64` if `self` is `JsonValue::Number`.
    pub fn as_f64(&self) -> Result<f64> {
        match self {
            Self::Number(n) => Ok(*n),
            _ => Err(NutsError::JsonError("expected JSON number".to_string())),
        }
    }

    /// Returns `bool` if `self` is `JsonValue::Bool`.
    pub fn as_bool(&self) -> Result<bool> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(NutsError::JsonError("expected JSON boolean".to_string())),
        }
    }

    /// Returns array slice if `self` is `JsonValue::Array`.
    pub fn as_array(&self) -> Result<&[JsonValue]> {
        match self {
            Self::Array(arr) => Ok(arr.as_slice()),
            _ => Err(NutsError::JsonError("expected JSON array".to_string())),
        }
    }

    /// Serializes `self` to compact JSON string.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => {
                if n.is_finite() {
                    out.push_str(&format!("{n}"));
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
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
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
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
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| NutsError::JsonError("unexpected EOF".to_string()))?;
        match b {
            b'n' => self.parse_null(),
            b't' | b'f' => self.parse_bool(),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(NutsError::JsonError(format!(
                "unexpected byte '{}' at {}",
                b as char, self.pos
            ))),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(NutsError::JsonError(format!(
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
            Err(NutsError::JsonError(format!(
                "invalid boolean at {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(NutsError::JsonError("expected '\"'".to_string()));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| NutsError::JsonError("unterminated escape".to_string()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err(NutsError::JsonError("invalid unicode escape".to_string()));
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|e| NutsError::JsonError(e.to_string()))?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|e| NutsError::JsonError(e.to_string()))?;
                        let ch = char::from_u32(code)
                            .ok_or_else(|| NutsError::JsonError("invalid codepoint".to_string()))?;
                        out.push(ch);
                        self.pos += 4;
                    }
                    _ => {
                        return Err(NutsError::JsonError(format!(
                            "unknown escape '\\{}'",
                            esc as char
                        )))
                    }
                }
            } else {
                if b < 0x20 {
                    return Err(NutsError::JsonError("unescaped control character".into()));
                }
                let width = match b {
                    0..=127 => 1,
                    128..=223 => 2,
                    224..=239 => 3,
                    _ => 4,
                };
                let rest = std::str::from_utf8(&self.bytes[self.pos..self.pos + width])
                    .map_err(|e| NutsError::JsonError(e.to_string()))?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| NutsError::JsonError("unexpected EOF".to_string()))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(NutsError::JsonError("unterminated string".to_string()))
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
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
            .map_err(|e| NutsError::JsonError(e.to_string()))?;
        let val: f64 = s
            .parse()
            .map_err(|_| NutsError::JsonError(format!("invalid number '{s}'")))?;
        if !val.is_finite() {
            return Err(NutsError::JsonError(format!("non-finite number '{s}'")));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(NutsError::JsonError(format!(
                        "expected ',' or ']' at {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '{'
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
            if self.peek() != Some(b':') {
                return Err(NutsError::JsonError(format!(
                    "expected ':' at {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(NutsError::JsonError(format!("duplicate key '{key}'")));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(NutsError::JsonError(format!(
                        "expected ',' or '}}' at {}",
                        self.pos
                    )))
                }
            }
        }
    }
}
