//! Ordered JSON shared by native commands and the browser kernel.
use std::ops::{Index, IndexMut};
#[path = "json/codec.rs"]
mod codec;
#[path = "json/ordered.rs"]
mod ordered;
#[path = "json/wire.rs"]
mod wire;
pub use crate::json;
pub use codec::*;
pub use ordered::IndexMap;
pub use wire::*;
pub type Map<K = String, V = Value> = IndexMap<K, V>;
#[derive(Debug)]
pub struct Error(String);
impl From<String> for Error {
    fn from(s: String) -> Self {
        Self(s)
    }
}
impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Self(s.into())
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
}
impl std::fmt::Display for Number {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        codec::write_json(&Value::Number(*self), f, false, 0)
    }
}
impl Number {
    pub fn as_f64(&self) -> Option<f64> {
        Some(match *self {
            Self::Unsigned(x) => x as f64,
            Self::Signed(x) => x as f64,
            Self::Float(x) => x,
        })
    }
    pub fn is_f64(&self) -> bool {
        matches!(self, Self::Float(_))
    }
}
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Value>),
    Object(Map),
}
impl Value {
    pub fn as_f64(&self) -> Option<f64> {
        if let Self::Number(n) = self {
            n.as_f64()
        } else {
            None
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        if let Self::Number(Number::Unsigned(x)) = self {
            Some(*x)
        } else {
            None
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        if let Self::Number(Number::Signed(x)) = self {
            Some(*x)
        } else {
            self.as_u64()?.try_into().ok()
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(x) = self {
            Some(*x)
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Self::String(x) = self {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        if let Self::Array(x) = self {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_array_mut(&mut self) -> Option<&mut Vec<Value>> {
        if let Self::Array(x) = self {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_object(&self) -> Option<&Map> {
        if let Self::Object(x) = self {
            Some(x)
        } else {
            None
        }
    }
    pub fn as_object_mut(&mut self) -> Option<&mut Map> {
        if let Self::Object(x) = self {
            Some(x)
        } else {
            None
        }
    }
    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }
    pub fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
    pub fn is_number(&self) -> bool {
        matches!(self, Self::Number(_))
    }
    pub fn is_f64(&self) -> bool {
        matches!(self, Self::Number(Number::Float(_)))
    }
    pub fn take(&mut self) -> Self {
        std::mem::take(self)
    }
    pub fn get(&self, k: impl Key) -> Option<&Value> {
        k.lookup(self)
    }
    pub fn get_mut(&mut self, k: impl Key) -> Option<&mut Value> {
        k.lookup_mut(self, false)
    }
    pub fn pointer(&self, path: &str) -> Option<&Value> {
        if path.is_empty() {
            return Some(self);
        }
        path.strip_prefix('/')?.split('/').try_fold(self, |v, k| {
            if v.is_array() {
                if k.starts_with('+') || k.len() > 1 && k.starts_with('0') {
                    return None;
                }
                v.get(k.parse::<usize>().ok()?)
            } else {
                v.get(k.replace("~1", "/").replace("~0", "~"))
            }
        })
    }
}
pub trait Key {
    fn lookup<'a>(&self, v: &'a Value) -> Option<&'a Value>;
    fn lookup_mut<'a>(&self, v: &'a mut Value, create: bool) -> Option<&'a mut Value>;
}
impl Key for usize {
    fn lookup<'a>(&self, v: &'a Value) -> Option<&'a Value> {
        v.as_array()?.get(*self)
    }
    fn lookup_mut<'a>(&self, v: &'a mut Value, _: bool) -> Option<&'a mut Value> {
        v.as_array_mut()?.get_mut(*self)
    }
}
macro_rules! key {
    ($t:ty) => {
        impl Key for $t {
            fn lookup<'a>(&self, v: &'a Value) -> Option<&'a Value> {
                let k: &str = self;
                v.as_object()?.get(k)
            }
            fn lookup_mut<'a>(&self, v: &'a mut Value, create: bool) -> Option<&'a mut Value> {
                let k: &str = self;
                if create && v.is_null() {
                    *v = Value::Object(Map::new())
                }
                let m = v.as_object_mut()?;
                if create && !m.contains_key(k) {
                    m.insert(k.into(), Value::Null);
                }
                m.get_mut(k)
            }
        }
    };
}
key!(&str);
key!(&String);
key!(String);
impl<K: Key> Index<K> for Value {
    type Output = Value;
    fn index(&self, k: K) -> &Value {
        self.get(k).unwrap_or(&Value::Null)
    }
}
impl<K: Key> IndexMut<K> for Value {
    #[expect(
        clippy::expect_used,
        reason = "Index requires a reference. Use get or get_mut at untrusted boundaries."
    )]
    fn index_mut(&mut self, k: K) -> &mut Value {
        k.lookup_mut(self, true).expect("invalid JSON index")
    }
}
macro_rules! compare {
    ($($t:ty),*) => {$(
        impl PartialEq<$t> for Value {
            fn eq(&self, x: &$t) -> bool { self == &x.encode() }
        }
        impl From<$t> for Value {
            fn from(x: $t) -> Self { x.encode() }
        }
    )*}
}
compare!(String, &str, bool, u8, u16, u32, u64, usize, i8, i16, i32, i64, isize, f32, f64);
impl PartialEq<str> for Value {
    fn eq(&self, x: &str) -> bool {
        self.as_str() == Some(x)
    }
}
impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        codec::write_json(self, f, f.alternate(), 0)
    }
}

// Match containers before Rust expressions so nested literals can mix types.
#[macro_export]
macro_rules! json {
    (@object $m:ident,) => {};
    (@object $m:ident,,) => {};
    (@array $m:ident,) => {};
    (@array $m:ident,,) => {};
    (@object $m:ident, $k:tt : null, $($rest:tt)*) => {{
        $m.insert(($k).into(), $crate::json!(null));
        $crate::json!(@object $m, $($rest)*);
    }};
    (@object $m:ident, $k:tt : { $($x:tt)* }, $($rest:tt)*) => {{
        $m.insert(($k).into(), $crate::json!({ $($x)* }));
        $crate::json!(@object $m, $($rest)*);
    }};
    (@object $m:ident, $k:tt : [ $($x:tt)* ], $($rest:tt)*) => {{
        $m.insert(($k).into(), $crate::json!([ $($x)* ]));
        $crate::json!(@object $m, $($rest)*);
    }};
    (@object $m:ident, $k:tt : $v:expr, $($rest:tt)*) => {{
        $m.insert(($k).into(), $crate::json::Encode::encode(&$v));
        $crate::json!(@object $m, $($rest)*);
    }};
    (@array $m:ident, null, $($rest:tt)*) => {{
        $m.push($crate::json!(null));
        $crate::json!(@array $m, $($rest)*);
    }};
    (@array $m:ident, { $($x:tt)* }, $($rest:tt)*) => {{
        $m.push($crate::json!({ $($x)* }));
        $crate::json!(@array $m, $($rest)*);
    }};
    (@array $m:ident, [ $($x:tt)* ], $($rest:tt)*) => {{
        $m.push($crate::json!([ $($x)* ]));
        $crate::json!(@array $m, $($rest)*);
    }};
    (@array $m:ident, $v:expr, $($rest:tt)*) => {{
        $m.push($crate::json::Encode::encode(&$v));
        $crate::json!(@array $m, $($rest)*);
    }};
    (null) => { $crate::json::Value::Null };
    ({}) => { $crate::json::Value::Object($crate::json::Map::new()) };
    ([]) => { $crate::json::Value::Array(Vec::new()) };
    ({$($x:tt)*}) => {{
        let mut m = $crate::json::Map::new();
        $crate::json!(@object m, $($x)*,);
        $crate::json::Value::Object(m)
    }};
    ([$($x:tt)*]) => {{
        let mut m = Vec::new();
        $crate::json!(@array m, $($x)*,);
        $crate::json::Value::Array(m)
    }};
    ($v:expr) => { $crate::json::Encode::encode(&$v) };
}
#[cfg(test)]
#[path = "json/tests.rs"]
mod tests;
