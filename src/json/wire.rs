use super::*;
use std::path::{Path, PathBuf};
pub trait Encode {
    fn encode(&self) -> Value;
    fn with_value<R>(&self, f: impl FnOnce(&Value) -> R) -> R {
        f(&self.encode())
    }
}
pub trait Decode: Sized {
    fn decode(v: &Value) -> Result<Self>;
    fn from_owned(v: Value) -> Result<Self> {
        Self::decode(&v)
    }
}
pub fn to_value(x: impl Encode) -> Result<Value> {
    Ok(x.encode())
}
pub fn from_value<T: Decode>(v: Value) -> Result<T> {
    T::from_owned(v)
}
impl Encode for Value {
    fn encode(&self) -> Value {
        self.clone()
    }
    fn with_value<R>(&self, f: impl FnOnce(&Value) -> R) -> R {
        f(self)
    }
}
impl Decode for Value {
    fn decode(v: &Value) -> Result<Self> {
        Ok(v.clone())
    }
    fn from_owned(v: Value) -> Result<Self> {
        Ok(v)
    }
}
impl<T: Encode + ?Sized> Encode for &T {
    fn encode(&self) -> Value {
        (**self).encode()
    }
}
impl<T: Encode + ?Sized> Encode for &mut T {
    fn encode(&self) -> Value {
        (**self).encode()
    }
}
impl<T: Decode> Decode for Box<T> {
    fn decode(v: &Value) -> Result<Self> {
        T::decode(v).map(Box::new)
    }
}
impl Encode for str {
    fn encode(&self) -> Value {
        Value::String(self.into())
    }
}
impl Encode for String {
    fn encode(&self) -> Value {
        self.as_str().encode()
    }
}
impl Encode for Path {
    fn encode(&self) -> Value {
        self.to_string_lossy().encode()
    }
}
impl Encode for PathBuf {
    fn encode(&self) -> Value {
        self.as_path().encode()
    }
}
impl Encode for std::borrow::Cow<'_, str> {
    fn encode(&self) -> Value {
        self.as_ref().encode()
    }
}
impl Encode for bool {
    fn encode(&self) -> Value {
        Value::Bool(*self)
    }
}
impl Decode for bool {
    fn decode(v: &Value) -> Result<Self> {
        v.as_bool().ok_or_else(|| "expected boolean".into())
    }
}
impl Decode for String {
    fn decode(v: &Value) -> Result<Self> {
        v.as_str().map(str::to_owned).ok_or_else(|| "expected string".into())
    }
}
impl Decode for PathBuf {
    fn decode(v: &Value) -> Result<Self> {
        String::decode(v).map(Self::from)
    }
}
macro_rules! integer {
    ($get:ident, $($t:ty),*) => {$(
        impl Encode for $t {
            fn encode(&self) -> Value {
                let x = *self as i128;
                Value::Number(if x < 0 { Number::Signed(x as i64) } else { Number::Unsigned(x as u64) })
            }
        }
        impl Decode for $t {
            fn decode(v: &Value) -> Result<Self> {
                v.$get().and_then(|x| Self::try_from(x).ok())
                    .ok_or_else(|| concat!("expected ", stringify!($t)).into())
            }
        }
    )*}
}
integer!(as_u64, u8, u16, u32, u64, usize);
integer!(as_i64, i8, i16, i32, i64, isize);
impl Encode for f64 {
    fn encode(&self) -> Value {
        if self.is_finite() {
            Value::Number(Number::Float(*self))
        } else {
            Value::Null
        }
    }
}
impl Encode for f32 {
    fn encode(&self) -> Value {
        (*self as f64).encode()
    }
}
impl Decode for f64 {
    fn decode(v: &Value) -> Result<Self> {
        v.as_f64().ok_or_else(|| "expected number".into())
    }
}
impl Decode for f32 {
    fn decode(v: &Value) -> Result<Self> {
        let x = f64::decode(v)? as f32;
        if x.is_finite() {
            Ok(x)
        } else {
            Err("number out of range".into())
        }
    }
}
impl<T: Encode> Encode for Option<T> {
    fn encode(&self) -> Value {
        self.as_ref().map_or(Value::Null, Encode::encode)
    }
}
impl<T: Decode> Decode for Option<T> {
    fn decode(v: &Value) -> Result<Self> {
        if v.is_null() {
            Ok(None)
        } else {
            T::decode(v).map(Some)
        }
    }
}
impl<T: Encode> Encode for [T] {
    fn encode(&self) -> Value {
        Value::Array(self.iter().map(Encode::encode).collect())
    }
}
impl<T: Encode> Encode for Vec<T> {
    fn encode(&self) -> Value {
        self.as_slice().encode()
    }
}
impl<T: Encode, const N: usize> Encode for [T; N] {
    fn encode(&self) -> Value {
        self.as_slice().encode()
    }
}
impl<T: Decode> Decode for Vec<T> {
    fn decode(v: &Value) -> Result<Self> {
        v.as_array()
            .ok_or("expected array")?
            .iter()
            .enumerate()
            .map(|(i, x)| T::decode(x).map_err(|e| format!("[{i}]: {e}").into()))
            .collect()
    }
}
impl<T: Decode, const N: usize> Decode for [T; N] {
    fn decode(v: &Value) -> Result<Self> {
        if v.as_array().map(Vec::len) != Some(N) {
            return Err(format!("expected array of length {N}").into());
        }
        Vec::<T>::decode(v)?.try_into().map_err(|_| "wrong length".into())
    }
}
impl<K: ToString, V: Encode> Encode for IndexMap<K, V> {
    fn encode(&self) -> Value {
        Value::Object(self.iter().map(|(k, v)| (k.to_string(), v.encode())).collect())
    }
}
impl<V: Decode> Decode for IndexMap<String, V> {
    fn decode(v: &Value) -> Result<Self> {
        object(v)?.iter().map(|(k, v)| Ok((k.clone(), V::decode(v).map_err(|e| context(k, e))?))).collect()
    }
}
macro_rules! tuple {
    ($($t:ident:$i:tt),*) => {
        impl<$($t:Encode),*> Encode for ($($t,)*) {
            fn encode(&self) -> Value {
                Value::Array(vec![$(self.$i.encode()),*])
            }
        }
    }
}
tuple!(A:0,B:1);
tuple!(A:0,B:1,C:2);
tuple!(A:0,B:1,C:2,D:3);

pub(crate) fn object(v: &Value) -> Result<&Map> {
    v.as_object().ok_or_else(|| "expected object".into())
}
fn context(k: &str, e: Error) -> Error {
    format!("{k:.80}: {e}").into()
}
pub(crate) fn field<T: Decode>(m: &Map, k: &str) -> Result<T> {
    T::decode(m.get(k).ok_or_else(|| format!("missing field `{k}`"))?).map_err(|e| context(k, e))
}
pub(crate) fn optional<T: Decode + Default>(m: &Map, k: &str) -> Result<T> {
    if m.contains_key(k) {
        field(m, k)
    } else {
        Ok(T::default())
    }
}
pub(crate) fn alias<T: Decode + Default>(m: &Map, k: &str, a: &str) -> Result<T> {
    if m.contains_key(a) {
        if m.contains_key(k) {
            return Err(format!("duplicate field `{k}`").into());
        }
        field(m, a)
    } else {
        optional(m, k)
    }
}
pub(crate) fn check_keys(m: &Map, keys: &[&str]) -> Result<()> {
    if let Some(k) = m.keys().find(|k| !keys.contains(&k.as_str())) {
        return Err(format!("unknown field `{k:.80}`").into());
    }
    Ok(())
}

// A record declares its wire keys in output order. Missing values and omission
// on output are independent (e.g. a missing Option may serialize as null).
macro_rules! record {
    (both $t:ident {$($fields:tt)*}) => {
        crate::json::record!(write $t {$($fields)*});
        crate::json::record!(read $t {$($fields)*});
    };
    (exact $t:ident {$($fields:tt)*}) => {
        crate::json::record!(write $t {$($fields)*});
        crate::json::record!(strict $t {$($fields)*});
    };
    (write $t:ident {$($f:ident : $key:literal $read:ident $write:ident $($alias:literal)?,)*}) => {
        impl crate::json::Encode for $t {
            fn encode(&self) -> crate::json::Value {
                let mut m = crate::json::Map::new();
                $(if crate::json::record!(@include $write self.$f) {
                    m.insert($key.into(), crate::json::Encode::encode(&self.$f));
                })*
                crate::json::Value::Object(m)
            }
        }
    };
    (@include always $v:expr) => { true };
    (@include some $v:expr) => { $v.is_some() };
    (@include nonempty $v:expr) => { !$v.is_empty() };
    ($mode:ident $t:ident {
        $($f:ident : $key:literal $read:ident $write:ident $($alias:literal)?,)*
        $(@skip $skip:ident,)*
    }) => {
        impl crate::json::Decode for $t {
            fn decode(v: &crate::json::Value) -> crate::json::Result<Self> {
                let m = crate::json::object(v)?;
                crate::json::record!(@check $mode m [$($key,)*]);
                Ok(Self {
                    $($f: crate::json::$read(m, $key $(,$alias)?)?,)*
                    $($skip: Default::default(),)*
                })
            }
        }
    };
    (@check strict $m:ident [$($key:literal,)*]) => {
        crate::json::check_keys($m, &[$($key,)*])?
    };
    (@check read $m:ident $keys:tt) => {};
}
pub(crate) use record;

#[allow(unused_macros)]
macro_rules! strings {
    ($t:ident {$($v:ident : $s:literal),*}) => {
        impl crate::json::Encode for $t {
            fn encode(&self) -> crate::json::Value {
                crate::json::Value::from(match self { $(Self::$v => $s),* })
            }
        }
        impl crate::json::Decode for $t {
            fn decode(v: &crate::json::Value) -> crate::json::Result<Self> {
                match v.as_str() {
                    $(Some($s) => Ok(Self::$v),)*
                    _ => Err(concat!("invalid ", stringify!($t)).into()),
                }
            }
        }
    }
}
#[allow(unused_imports)]
pub(crate) use strings;
