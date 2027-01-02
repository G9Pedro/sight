//! Field access for control and camera documents, with errors that name the field.
use crate::error::{Error, Result};
use crate::json::{Decode, Map, Value};

pub(super) struct Fields<'a> {
    map: &'a Map,
    at: String,
}

impl<'a> Fields<'a> {
    pub fn new(v: &'a Value, at: impl Into<String>) -> Result<Self> {
        let at = at.into();
        let map = v.as_object().ok_or_else(|| Error::InvalidInput(format!("{at}: expected an object")))?;
        Ok(Fields { map, at })
    }
    pub fn strict(v: &'a Value, at: impl Into<String>, known: &[&[&str]]) -> Result<Self> {
        let f = Self::new(v, at)?;
        if let Some(k) = f.map.keys().find(|k| !known.iter().any(|set| set.contains(&k.as_str()))) {
            return Err(f.error(&format!("unknown field `{k:.80}`")));
        }
        Ok(f)
    }
    pub fn error(&self, what: &str) -> Error {
        Error::InvalidInput(format!("{}: {what}", self.at))
    }
    pub fn path(&self, key: &str) -> String {
        format!("{}.{key}", self.at)
    }
    pub fn get(&self, key: &str) -> Option<&'a Value> {
        self.map.get(key).filter(|v| !v.is_null())
    }
    pub fn need(&self, key: &str) -> Result<&'a Value> {
        self.get(key).ok_or_else(|| self.error(&format!("`{key}` is required")))
    }
    fn decode<T: Decode>(&self, key: &str, v: &Value) -> Result<T> {
        T::decode(v).map_err(|e| self.error(&format!("`{key}`: {e}")))
    }
    pub fn field<T: Decode>(&self, key: &str) -> Result<T> {
        self.decode(key, self.need(key)?)
    }
    pub fn opt<T: Decode>(&self, key: &str) -> Result<Option<T>> {
        self.get(key).map(|v| self.decode(key, v)).transpose()
    }
    pub fn or<T: Decode>(&self, key: &str, default: T) -> Result<T> {
        Ok(self.opt(key)?.unwrap_or(default))
    }
    pub fn text(&self, key: &str) -> Result<String> {
        let s: String = self.field(key)?;
        if s.trim().is_empty() {
            return Err(self.error(&format!("`{key}` is empty")));
        }
        Ok(s)
    }
    pub fn num(&self, key: &str) -> Result<f64> {
        self.check(key, self.field(key)?, |_| true, "a finite number")
    }
    pub fn num_or(&self, key: &str, default: f64) -> Result<f64> {
        self.check(key, self.or(key, default)?, |_| true, "a finite number")
    }
    pub fn positive(&self, key: &str) -> Result<f64> {
        self.check(key, self.field(key)?, |x| x > 0., "a positive number")
    }
    pub fn positive_opt(&self, key: &str) -> Result<Option<f64>> {
        self.opt(key)?.map(|x| self.check(key, x, |x| x > 0., "a positive number")).transpose()
    }
    pub fn non_negative_opt(&self, key: &str) -> Result<Option<f64>> {
        self.opt(key)?.map(|x| self.check(key, x, |x| x >= 0., "a non-negative number")).transpose()
    }
    pub fn check(&self, key: &str, x: f64, ok: impl Fn(f64) -> bool, what: &str) -> Result<f64> {
        if x.is_finite() && ok(x) {
            Ok(x)
        } else {
            Err(self.error(&format!("`{key}` must be {what}")))
        }
    }
    pub fn vec<const N: usize>(&self, key: &str) -> Result<[f64; N]> {
        let v: [f64; N] = self.field(key)?;
        if v.iter().all(|x| x.is_finite()) {
            Ok(v)
        } else {
            Err(self.error(&format!("`{key}` must hold finite numbers")))
        }
    }
    pub fn list(&self, key: &str) -> Result<&'a [Value]> {
        match self.get(key) {
            None => Ok(&[]),
            Some(v) => self.array(key, v),
        }
    }
    pub fn nonempty(&self, key: &str) -> Result<&'a [Value]> {
        let a = self.array(key, self.need(key)?)?;
        if a.is_empty() {
            return Err(self.error(&format!("`{key}` is empty")));
        }
        Ok(a)
    }
    fn array(&self, key: &str, v: &'a Value) -> Result<&'a [Value]> {
        v.as_array().map(Vec::as_slice).ok_or_else(|| self.error(&format!("`{key}` must be an array")))
    }
}
