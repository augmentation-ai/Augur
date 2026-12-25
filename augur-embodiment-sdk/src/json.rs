//! Minimal strict JSON value, parser, and compact writer (pure std, zero crates).
//!
//! Used by every `augur-embodiment-sdk` module so the crate stays dependency-free.
//! Parsing is fail-closed: depth-capped, size-capped, rejects control characters
//! inside strings outside of standard escapes, and rejects trailing garbage.

use std::collections::BTreeMap;

pub const MAX_JSON_DEPTH: usize = 8;
pub const MAX_JSON_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Obj(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
        let mut map = BTreeMap::new();
        for (k, v) in pairs {
            map.insert(k.to_string(), v);
        }
        JsonValue::Obj(map)
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Obj(m) => m.get(key),
            _ => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(JsonValue::Str(s)) => Some(s),
            _ => None,
        }
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        match self.get(key) {
            Some(JsonValue::Int(i)) => Some(*i),
            Some(JsonValue::Float(f)) if f.fract() == 0.0 && f.is_finite() => Some(*f as i64),
            _ => None,
        }
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        match self.get(key) {
            Some(JsonValue::Int(i)) => Some(*i as f64),
            Some(JsonValue::Float(f)) => Some(*f),
            _ => None,
        }
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.get(key) {
            Some(JsonValue::Bool(b)) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&Vec<JsonValue>> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Obj(m) => Some(m),
            _ => None,
        }
    }

    /// Compact 7-bit-ASCII-safe serialization. Non-ASCII and control characters
    /// inside strings are dropped (fail-closed sanitization, never panics).
    pub fn to_compact_string(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out);
        out
    }
}

fn write_json(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(i) => out.push_str(&i.to_string()),
        JsonValue::Float(f) => {
            if f.is_finite() {
                let s = format!("{}", f);
                out.push_str(&s);
            } else {
                out.push_str("0");
            }
        }
        JsonValue::Str(s) => write_json_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        JsonValue::Obj(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_string(k, out);
                out.push(':');
                write_json(val, out);
            }
            out.push('}');
        }
    }
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || !c.is_ascii() => {}
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn strict_parse(text: &str) -> Result<JsonValue, String> {
    if text.len() > MAX_JSON_BYTES {
        return Err(format!("json input too large ({} bytes)", text.len()));
    }
    let bytes: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    let value = parse_value(&bytes, &mut pos, 0)?;
    skip_ws(&bytes, &mut pos);
    if pos != bytes.len() {
        return Err("trailing garbage after json value".to_string());
    }
    Ok(value)
}

fn skip_ws(b: &[char], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], ' ' | '\t' | '\n' | '\r') {
        *pos += 1;
    }
}

fn parse_value(b: &[char], pos: &mut usize, depth: usize) -> Result<JsonValue, String> {
    if depth > MAX_JSON_DEPTH {
        return Err("json depth cap exceeded".to_string());
    }
    skip_ws(b, pos);
    if *pos >= b.len() {
        return Err("unexpected end of json".to_string());
    }
    match b[*pos] {
        'n' => {
            expect_word(b, pos, "null")?;
            Ok(JsonValue::Null)
        }
        't' => {
            expect_word(b, pos, "true")?;
            Ok(JsonValue::Bool(true))
        }
        'f' => {
            expect_word(b, pos, "false")?;
            Ok(JsonValue::Bool(false))
        }
        '"' => Ok(JsonValue::Str(parse_string(b, pos)?)),
        '[' => {
            *pos += 1;
            let mut items = Vec::new();
            skip_ws(b, pos);
            if *pos < b.len() && b[*pos] == ']' {
                *pos += 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                items.push(parse_value(b, pos, depth + 1)?);
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(',') => {
                        *pos += 1;
                    }
                    Some(']') => {
                        *pos += 1;
                        return Ok(JsonValue::Array(items));
                    }
                    _ => return Err("expected ',' or ']' in array".to_string()),
                }
            }
        }
        '{' => {
            *pos += 1;
            let mut map = BTreeMap::new();
            skip_ws(b, pos);
            if *pos < b.len() && b[*pos] == '}' {
                *pos += 1;
                return Ok(JsonValue::Obj(map));
            }
            loop {
                skip_ws(b, pos);
                let key = parse_string(b, pos)?;
                skip_ws(b, pos);
                if b.get(*pos) != Some(&':') {
                    return Err("expected ':' in object".to_string());
                }
                *pos += 1;
                let val = parse_value(b, pos, depth + 1)?;
                map.insert(key, val);
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(',') => {
                        *pos += 1;
                    }
                    Some('}') => {
                        *pos += 1;
                        return Ok(JsonValue::Obj(map));
                    }
                    _ => return Err("expected ',' or '}' in object".to_string()),
                }
            }
        }
        c if c == '-' || c.is_ascii_digit() => {
            let _ = c;
            parse_number(b, pos)
        }
        _ => Err(format!("unexpected json character at position {}", pos)),
    }
}

fn expect_word(b: &[char], pos: &mut usize, word: &str) -> Result<(), String> {
    for c in word.chars() {
        if b.get(*pos) != Some(&c) {
            return Err(format!("invalid json literal, expected {:?}", word));
        }
        *pos += 1;
    }
    Ok(())
}

fn parse_string(b: &[char], pos: &mut usize) -> Result<String, String> {
    if b.get(*pos) != Some(&'"') {
        return Err("expected string".to_string());
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < b.len() {
        let c = b[*pos];
        *pos += 1;
        match c {
            '"' => return Ok(out),
            '\\' => {
                let esc = b.get(*pos).copied().ok_or("unterminated escape")?;
                *pos += 1;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' | 'f' => out.push(' '),
                    'u' => {
                        // Strictly require 4 hex digits; decode only safe ASCII ranges,
                        // drop everything else (fail-closed sanitization).
                        let mut code = 0u32;
                        for _ in 0..4 {
                            let h = b.get(*pos).copied().ok_or("unterminated \\u escape")?;
                            *pos += 1;
                            let d = h.to_digit(16).ok_or("invalid \\u hex digit")?;
                            code = code * 16 + d;
                        }
                        if (0x20..0x7f).contains(&code) {
                            out.push(char::from_u32(code).unwrap_or(' '));
                        }
                    }
                    _ => return Err(format!("unsupported escape \\{}", esc)),
                }
            }
            c if (c as u32) < 0x20 => return Err("control character in json string".to_string()),
            c if c.is_ascii() => out.push(c),
            _ => {}
        }
    }
    Err("unterminated string".to_string())
}

fn parse_number(b: &[char], pos: &mut usize) -> Result<JsonValue, String> {
    let start = *pos;
    if b.get(*pos) == Some(&'-') {
        *pos += 1;
    }
    while *pos < b.len()
        && (b[*pos].is_ascii_digit() || matches!(b[*pos], '.' | 'e' | 'E' | '+' | '-'))
    {
        *pos += 1;
    }
    let text: String = b[start..*pos].iter().collect();
    if text.contains('.') || text.contains('e') || text.contains('E') {
        let f: f64 = text
            .parse()
            .map_err(|_| format!("invalid json number {:?}", text))?;
        if !f.is_finite() {
            return Err("non-finite json number".to_string());
        }
        Ok(JsonValue::Float(f))
    } else {
        let i: i64 = text
            .parse()
            .map_err(|_| format!("invalid json integer {:?}", text))?;
        Ok(JsonValue::Int(i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_basics() {
        let v = JsonValue::obj(vec![
            ("a", JsonValue::Int(3)),
            ("b", JsonValue::Str("hi\"there".to_string())),
            (
                "c",
                JsonValue::Array(vec![JsonValue::Bool(true), JsonValue::Null]),
            ),
        ]);
        let s = v.to_compact_string();
        let back = strict_parse(&s).unwrap();
        assert_eq!(v, back);
    }

    #[test]
    fn rejects_garbage_and_depth() {
        assert!(strict_parse("{\"a\":1} trailing").is_err());
        let deep = "[".repeat(20) + &"]".repeat(20);
        assert!(strict_parse(&deep).is_err());
        assert!(strict_parse("{\"a\":}").is_err());
    }

    #[test]
    fn drops_non_ascii() {
        let v = JsonValue::Str("hello ok".to_string());
        let s = v.to_compact_string();
        assert_eq!(s, "\"hello ok\"");
    }
}
