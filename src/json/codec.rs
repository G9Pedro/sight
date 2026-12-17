use super::*;
use std::fmt::{self, Write};
const DEPTH: usize = 128;
pub fn from_slice<T: Decode>(b: &[u8]) -> Result<T> {
    from_str(std::str::from_utf8(b).map_err(|e| e.to_string())?)
}
pub fn from_str<T: Decode>(s: &str) -> Result<T> {
    let mut p = Parser { s, i: 0 };
    let v = p.value(0)?;
    p.space();
    if p.i != s.len() {
        return p.fail("trailing input");
    }
    from_value(v)
}
struct Parser<'a> {
    s: &'a str,
    i: usize,
}
impl Parser<'_> {
    fn fail<T>(&self, msg: &str) -> Result<T> {
        Err(format!("{msg} at byte {}", self.i).into())
    }
    fn peek(&self) -> u8 {
        self.s.as_bytes().get(self.i).copied().unwrap_or(0)
    }
    fn eat(&mut self, c: u8) -> bool {
        if self.peek() != c {
            return false;
        }
        self.i += 1;
        true
    }
    fn space(&mut self) {
        while matches!(self.peek(), b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1
        }
    }
    fn value(&mut self, d: usize) -> Result<Value> {
        self.space();
        if d >= DEPTH {
            return self.fail("JSON nesting limit exceeded");
        }
        match self.peek() {
            b'"' => self.string().map(Value::String),
            b'{' | b'[' => {
                let object = self.peek() == b'{';
                let end = if object { b'}' } else { b']' };
                self.i += 1;
                self.space();
                let mut m = Map::new();
                let mut a = Vec::new();
                if !self.eat(end) {
                    loop {
                        if object {
                            let key = self.string()?;
                            self.space();
                            if !self.eat(b':') {
                                return self.fail("expected colon");
                            }
                            m.insert(key, self.value(d + 1)?);
                        } else {
                            a.push(self.value(d + 1)?)
                        }
                        self.space();
                        if self.eat(end) {
                            break;
                        }
                        if !self.eat(b',') {
                            return self.fail("expected comma or closing delimiter");
                        }
                        self.space()
                    }
                }
                Ok(if object { Value::Object(m) } else { Value::Array(a) })
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => {
                for (s, v) in
                    [("null", Value::Null), ("true", Value::Bool(true)), ("false", Value::Bool(false))]
                {
                    if self.s[self.i..].starts_with(s) {
                        self.i += s.len();
                        return Ok(v);
                    }
                }
                self.fail("expected JSON value")
            }
        }
    }
    fn digits(&mut self) -> Result<()> {
        if !self.peek().is_ascii_digit() {
            return self.fail("expected digit");
        }
        while self.peek().is_ascii_digit() {
            self.i += 1
        }
        Ok(())
    }
    fn number(&mut self) -> Result<Value> {
        let start = self.i;
        self.eat(b'-');
        if !self.eat(b'0') {
            self.digits()?
        }
        let mut float = self.eat(b'.');
        if float {
            self.digits()?
        }
        if self.eat(b'e') || self.eat(b'E') {
            float = true;
            if !self.eat(b'-') {
                self.eat(b'+');
            }
            self.digits()?
        }
        let s = &self.s[start..self.i];
        if !float && s != "-0" {
            if let Ok(x) = s.parse::<u64>() {
                return Ok(x.encode());
            }
            if let Ok(x) = s.parse::<i64>() {
                return Ok(x.encode());
            }
        }
        match s.parse::<f64>() {
            Ok(x) if x.is_finite() => Ok(x.encode()),
            _ => self.fail("number out of range"),
        }
    }
    fn hex(&mut self) -> Result<u32> {
        let mut n = 0;
        for _ in 0..4 {
            let Some(x) = (self.peek() as char).to_digit(16) else {
                return self.fail("invalid Unicode escape");
            };
            n = n * 16 + x;
            self.i += 1
        }
        Ok(n)
    }
    fn string(&mut self) -> Result<String> {
        if !self.eat(b'"') {
            return self.fail("expected string");
        }
        let mut out = String::new();
        loop {
            let start = self.i;
            while !matches!(self.peek(), 0..=31 | b'"' | b'\\') {
                self.i += 1
            }
            out.push_str(&self.s[start..self.i]);
            if self.eat(b'"') {
                return Ok(out);
            }
            if !self.eat(b'\\') {
                return self.fail("control character or unterminated string");
            }
            let c = self.peek();
            if c == 0 {
                return self.fail("missing escape");
            }
            self.i += 1;
            out.push(match c {
                b'"' | b'\\' | b'/' => c as char,
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'f' => '\x0c',
                b'b' => '\x08',
                b'u' => {
                    let mut n = self.hex()?;
                    if (0xd800..=0xdbff).contains(&n) {
                        if !self.eat(b'\\') || !self.eat(b'u') {
                            return self.fail("missing low surrogate");
                        }
                        let low = self.hex()?;
                        if !(0xdc00..=0xdfff).contains(&low) {
                            return self.fail("invalid low surrogate");
                        }
                        n = 0x10000 + ((n - 0xd800) << 10) + (low - 0xdc00)
                    }
                    let Some(ch) = char::from_u32(n) else {
                        return self.fail("invalid surrogate");
                    };
                    ch
                }
                _ => return self.fail("invalid escape"),
            })
        }
    }
}
fn quote(s: &str, w: &mut impl Write) -> fmt::Result {
    w.write_char('"')?;
    for ch in s.chars() {
        match ch {
            '"' => w.write_str("\\\"")?,
            '\\' => w.write_str("\\\\")?,
            '\n' => w.write_str("\\n")?,
            '\r' => w.write_str("\\r")?,
            '\t' => w.write_str("\\t")?,
            '\x08' => w.write_str("\\b")?,
            '\x0c' => w.write_str("\\f")?,
            c if c < ' ' => write!(w, "\\u{:04x}", c as u32)?,
            c => w.write_char(c)?,
        }
    }
    w.write_char('"')
}
pub(super) fn write_json(v: &Value, w: &mut impl Write, pretty: bool, d: usize) -> fmt::Result {
    if d >= DEPTH {
        return Err(fmt::Error);
    }
    match v {
        Value::Null => w.write_str("null"),
        Value::Bool(b) => write!(w, "{b}"),
        Value::String(s) => quote(s, w),
        Value::Number(n) => match n {
            Number::Unsigned(x) => write!(w, "{x}"),
            Number::Signed(x) => write!(w, "{x}"),
            Number::Float(x) if x.is_finite() => write!(w, "{x:?}"),
            _ => w.write_str("null"),
        },
        Value::Array(_) | Value::Object(_) => {
            let object = v.is_object();
            w.write_char(if object { '{' } else { '[' })?;
            let mut empty = true;
            let mut child = |key: Option<&str>, x: &Value| -> fmt::Result {
                if !empty {
                    w.write_char(',')?
                }
                empty = false;
                if pretty {
                    write!(w, "\n{:width$}", "", width = 2 * d + 2)?
                }
                if let Some(k) = key {
                    quote(k, w)?;
                    w.write_str(if pretty { ": " } else { ":" })?
                }
                write_json(x, w, pretty, d + 1)
            };
            if let Value::Array(a) = v {
                for x in a {
                    child(None, x)?
                }
            } else if let Value::Object(m) = v {
                for (k, x) in m {
                    child(Some(k), x)?
                }
            }
            if pretty && !empty {
                write!(w, "\n{:width$}", "", width = 2 * d)?
            }
            w.write_char(if object { '}' } else { ']' })
        }
    }
}
fn render<T: Encode + ?Sized>(x: &T, pretty: bool) -> Result<String> {
    let mut s = String::new();
    x.with_value(|v| write_json(v, &mut s, pretty, 0))
        .map_err(|_| "JSON nesting limit exceeded".to_string())?;
    Ok(s)
}
pub fn to_string<T: Encode + ?Sized>(x: &T) -> Result<String> {
    render(x, false)
}
pub fn to_string_pretty<T: Encode + ?Sized>(x: &T) -> Result<String> {
    render(x, true)
}
pub fn to_vec<T: Encode + ?Sized>(x: &T) -> Result<Vec<u8>> {
    to_string(x).map(String::into_bytes)
}
