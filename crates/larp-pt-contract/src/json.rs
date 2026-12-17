//! A small, strict JSON parser and canonical serializer in pure `std`.
//!
//! Strictness (anything else is an error, never a guess):
//! * input must be UTF-8 without a byte-order mark, at most [`MAX_BYTES`];
//! * numbers are unsigned 64-bit integers: no sign, fraction, exponent or
//!   leading zero;
//! * object keys are unique;
//! * raw control characters inside strings are rejected;
//! * nesting is limited to [`MAX_DEPTH`]; nothing may follow the value
//!   except JSON whitespace.
//!
//! Canonical form ([`to_canonical`]): object keys sorted by byte order, no
//! insignificant whitespace, integers in plain decimal, strings escaped the
//! way Python's `json.dumps(..., ensure_ascii=False)` escapes them. This is
//! byte-identical to
//! `json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
use crate::error::JsonError;

/// Largest accepted document (16 MiB).
pub const MAX_BYTES: usize = 16 << 20;
/// Deepest accepted nesting of arrays and objects.
pub const MAX_DEPTH: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(u64),
    String(String),
    Array(Vec<Value>),
    /// Members in document order; keys are unique.
    Object(Vec<(String, Value)>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        if let Self::Number(n) = self { Some(*n) } else { None }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Self::String(s) = self { Some(s) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Self::Array(a) = self { Some(a) } else { None }
    }
    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        if let Self::Object(o) = self { Some(o) } else { None }
    }
    /// Member lookup on an object.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object()?.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

/// Parses one strict JSON document.
pub fn parse(input: &[u8]) -> Result<Value, JsonError> {
    if input.len() > MAX_BYTES {
        return Err(JsonError::TooLarge { len: input.len(), limit: MAX_BYTES });
    }
    let text = std::str::from_utf8(input).map_err(|_| JsonError::NotUtf8)?;
    let mut p = Parser { src: text.as_bytes(), text, at: 0 };
    p.skip_ws();
    let value = p.value(0)?;
    p.skip_ws();
    if p.at != p.src.len() {
        return Err(JsonError::TrailingData { at: p.at });
    }
    Ok(value)
}

struct Parser<'a> {
    src: &'a [u8],
    text: &'a str,
    at: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.src.get(self.at) {
            self.at += 1;
        }
    }

    fn peek(&self) -> Result<u8, JsonError> {
        self.src.get(self.at).copied().ok_or(JsonError::UnexpectedEnd)
    }

    fn expect(&mut self, byte: u8) -> Result<(), JsonError> {
        let found = self.peek()?;
        if found != byte {
            return Err(JsonError::UnexpectedByte { byte: found, at: self.at });
        }
        self.at += 1;
        Ok(())
    }

    fn literal(&mut self, word: &str, value: Value) -> Result<Value, JsonError> {
        for &b in word.as_bytes() {
            self.expect(b)?;
        }
        Ok(value)
    }

    fn value(&mut self, depth: usize) -> Result<Value, JsonError> {
        match self.peek()? {
            b'{' | b'[' if depth >= MAX_DEPTH => Err(JsonError::TooDeep { limit: MAX_DEPTH }),
            b'{' => self.object(depth),
            b'[' => self.array(depth),
            b'"' => self.string().map(Value::String),
            b'0'..=b'9' => self.number(),
            b't' => self.literal("true", Value::Bool(true)),
            b'f' => self.literal("false", Value::Bool(false)),
            b'n' => self.literal("null", Value::Null),
            byte => Err(JsonError::UnexpectedByte { byte, at: self.at }),
        }
    }

    fn number(&mut self) -> Result<Value, JsonError> {
        let start = self.at;
        while let Some(b'0'..=b'9') = self.src.get(self.at) {
            self.at += 1;
        }
        let digits = &self.text[start..self.at];
        let leading_zero = digits.len() > 1 && digits.starts_with('0');
        let continues = matches!(self.src.get(self.at), Some(b'.' | b'e' | b'E' | b'-' | b'+'));
        if leading_zero || continues {
            return Err(JsonError::InvalidNumber { at: start });
        }
        digits.parse::<u64>().map(Value::Number).map_err(|_| JsonError::InvalidNumber { at: start })
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let at = self.at;
        let digits = self.text.get(at..at + 4).ok_or(JsonError::InvalidEscape { at })?;
        if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(JsonError::InvalidEscape { at });
        }
        self.at += 4;
        u32::from_str_radix(digits, 16).map_err(|_| JsonError::InvalidEscape { at })
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let start = self.at;
            while let Some(&b) = self.src.get(self.at) {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.at += 1;
            }
            // `"` and `\` are ASCII, so both cut points are char boundaries.
            out.push_str(&self.text[start..self.at]);
            match self.peek()? {
                b'"' => {
                    self.at += 1;
                    return Ok(out);
                }
                b'\\' => {
                    let at = self.at;
                    self.at += 1;
                    let code = self.peek()?;
                    self.at += 1;
                    out.push(match code {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.unicode_escape(at)?,
                        _ => return Err(JsonError::InvalidEscape { at }),
                    });
                }
                _ => return Err(JsonError::ControlCharacter { at: self.at }),
            }
        }
    }

    fn unicode_escape(&mut self, at: usize) -> Result<char, JsonError> {
        let first = self.hex4()?;
        let scalar = match first {
            0xD800..=0xDBFF => {
                if self.src.get(self.at) != Some(&b'\\') || self.src.get(self.at + 1) != Some(&b'u') {
                    return Err(JsonError::InvalidEscape { at });
                }
                self.at += 2;
                let second = self.hex4()?;
                if !(0xDC00..=0xDFFF).contains(&second) {
                    return Err(JsonError::InvalidEscape { at });
                }
                0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
            }
            0xDC00..=0xDFFF => return Err(JsonError::InvalidEscape { at }),
            other => other,
        };
        char::from_u32(scalar).ok_or(JsonError::InvalidEscape { at })
    }

    fn array(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek()? == b']' {
            self.at += 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.at += 1,
                b']' => {
                    self.at += 1;
                    return Ok(Value::Array(items));
                }
                byte => return Err(JsonError::UnexpectedByte { byte, at: self.at }),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.expect(b'{')?;
        let mut members: Vec<(String, Value)> = Vec::new();
        self.skip_ws();
        if self.peek()? == b'}' {
            self.at += 1;
            return Ok(Value::Object(members));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            if members.iter().any(|(k, _)| *k == key) {
                return Err(JsonError::DuplicateKey { key });
            }
            self.skip_ws();
            self.expect(b':')?;
            self.skip_ws();
            let value = self.value(depth + 1)?;
            members.push((key, value));
            self.skip_ws();
            match self.peek()? {
                b',' => self.at += 1,
                b'}' => {
                    self.at += 1;
                    return Ok(Value::Object(members));
                }
                byte => return Err(JsonError::UnexpectedByte { byte, at: self.at }),
            }
        }
    }
}

/// Serialises `value` in canonical form (see the module documentation).
pub fn to_canonical(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

fn write_value(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Value::Object(members) => {
            let mut sorted: Vec<&(String, Value)> = members.iter().collect();
            sorted.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            out.push('{');
            for (i, (key, item)) in sorted.into_iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                write_value(item, out);
            }
            out.push('}');
        }
    }
}

fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_value_kind() {
        let v = parse(br#" {"a":[1,2,{"b":null}],"c":"x\n\u00e9\ud83d\ude00","d":true,"e":false,"f":18446744073709551615} "#).unwrap();
        assert_eq!(v.get("f").and_then(Value::as_u64), Some(u64::MAX));
        assert_eq!(v.get("c").and_then(Value::as_str), Some("x\n\u{e9}\u{1F600}"));
        assert_eq!(v.get("d").and_then(Value::as_bool), Some(true));
        assert_eq!(v.get("a").and_then(Value::as_array).map(<[Value]>::len), Some(3));
    }

    #[test]
    fn rejects_everything_outside_the_strict_subset() {
        let bad: &[&[u8]] = &[
            b"", b" ", b"01", b"-1", b"1.0", b"1e3", b"18446744073709551616", b"[1,]", b"{\"a\":1,}",
            b"{\"a\":1,\"a\":2}", b"\"\x01\"", b"\"\\x\"", b"\"\\ud800\"", b"\"\\udc00\"", b"[1] 2", b"tru",
            b"{a:1}", b"'a'", b"\xef\xbb\xbf{}", b"\xff", b"[1 2]", b"{\"a\" 1}", b"\"abc", b"nul", b"NaN",
        ];
        for doc in bad {
            assert!(parse(doc).is_err(), "{:?}", String::from_utf8_lossy(doc));
        }
        let deep = "[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1);
        assert_eq!(parse(deep.as_bytes()), Err(JsonError::TooDeep { limit: MAX_DEPTH }));
        let ok = "[".repeat(MAX_DEPTH) + &"]".repeat(MAX_DEPTH);
        assert!(parse(ok.as_bytes()).is_ok());
    }

    #[test]
    fn canonical_form_sorts_keys_and_round_trips() {
        let v = parse(b"{ \"b\" : [ 1 , \"q\\\"\\\\\\u0001\\t\" ] , \"a\" : { \"z\":0, \"y\":false } }").unwrap();
        let text = to_canonical(&v);
        assert_eq!(text, "{\"a\":{\"y\":false,\"z\":0},\"b\":[1,\"q\\\"\\\\\\u0001\\t\"]}");
        let again = parse(text.as_bytes()).unwrap();
        assert_eq!(to_canonical(&again), text);
    }
}
