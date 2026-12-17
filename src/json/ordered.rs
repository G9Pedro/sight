//! Small maps avoid a second allocation. Index larger collections for scene lookups.
use std::{
    borrow::Borrow,
    collections::HashMap,
    hash::Hash,
    ops::{Index, IndexMut},
};
#[derive(Debug, Clone)]
pub struct IndexMap<K, V> {
    items: Vec<(K, V)>,
    // Keep the index out of line so scalar JSON values stay small.
    #[expect(
        clippy::box_collection,
        reason = "Inline HashMap would enlarge every JSON value, even a scalar"
    )]
    positions: Option<Box<HashMap<K, usize>>>,
}
impl<K, V> Default for IndexMap<K, V> {
    fn default() -> Self {
        Self { items: vec![], positions: None }
    }
}
fn refs<K, V>((k, v): &(K, V)) -> (&K, &V) {
    (k, v)
}
fn refs_mut<K, V>((k, v): &mut (K, V)) -> (&K, &mut V) {
    (k, v)
}
impl<K, V> IndexMap<K, V> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn first(&self) -> Option<(&K, &V)> {
        self.items.first().map(refs)
    }
    pub fn iter(&self) -> <&Self as IntoIterator>::IntoIter {
        self.into_iter()
    }
    pub fn iter_mut(&mut self) -> <&mut Self as IntoIterator>::IntoIter {
        self.into_iter()
    }
    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &K> + ExactSizeIterator {
        self.items.iter().map(|x| &x.0)
    }
    pub fn values(&self) -> impl DoubleEndedIterator<Item = &V> + ExactSizeIterator {
        self.items.iter().map(|x| &x.1)
    }
    pub fn values_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut V> + ExactSizeIterator {
        self.items.iter_mut().map(|x| &mut x.1)
    }
    pub fn into_values(self) -> impl Iterator<Item = V> {
        self.items.into_iter().map(|x| x.1)
    }
    pub fn clear(&mut self) {
        self.items.clear();
        self.positions = None
    }
}
impl<K: Hash + Eq, V> IndexMap<K, V> {
    pub fn get_index_of<Q: Hash + Eq + ?Sized>(&self, k: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
    {
        if let Some(p) = &self.positions {
            p.get(k).copied()
        } else {
            self.items.iter().position(|(a, _)| a.borrow() == k)
        }
    }
    pub fn get<Q: Hash + Eq + ?Sized>(&self, k: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.get_index_of(k).map(|i| &self.items[i].1)
    }
    pub fn get_mut<Q: Hash + Eq + ?Sized>(&mut self, k: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        self.get_index_of(k).map(|i| &mut self.items[i].1)
    }
    pub fn contains_key<Q: Hash + Eq + ?Sized>(&self, k: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.get_index_of(k).is_some()
    }
}
impl<K: Hash + Eq + Clone, V> IndexMap<K, V> {
    fn reindex(&mut self) {
        self.positions = (self.len() > 16)
            .then(|| Box::new(self.keys().cloned().enumerate().map(|(i, k)| (k, i)).collect()))
    }
    fn push(&mut self, k: K, v: V) {
        let i = self.len();
        if let Some(p) = &mut self.positions {
            p.insert(k.clone(), i);
        }
        self.items.push((k, v));
        if i == 16 {
            self.reindex()
        }
    }
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        if let Some(old) = self.get_mut(&k) {
            return Some(std::mem::replace(old, v));
        }
        self.push(k, v);
        None
    }
    pub fn entry(&mut self, k: K) -> Entry<'_, K, V> {
        Entry(self, k)
    }
    pub fn shift_remove<Q: Hash + Eq + ?Sized>(&mut self, k: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let i = self.get_index_of(k)?;
        let v = self.items.remove(i).1;
        self.reindex();
        Some(v)
    }
    pub fn remove<Q: Hash + Eq + ?Sized>(&mut self, k: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        self.shift_remove(k)
    }
    pub fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        self.items.retain_mut(|(k, v)| f(k, v));
        self.reindex()
    }
}
pub struct Entry<'a, K, V>(&'a mut IndexMap<K, V>, K);
impl<'a, K: Hash + Eq + Clone, V> Entry<'a, K, V> {
    pub fn or_insert(self, v: V) -> &'a mut V {
        self.or_insert_with(|| v)
    }
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        self.or_insert_with(V::default)
    }
    pub fn or_insert_with(self, f: impl FnOnce() -> V) -> &'a mut V {
        let i = self.0.get_index_of(&self.1).unwrap_or_else(|| {
            self.0.push(self.1, f());
            self.0.len() - 1
        });
        &mut self.0.items[i].1
    }
}
impl<K: Hash + Eq, V: PartialEq> PartialEq for IndexMap<K, V> {
    fn eq(&self, b: &Self) -> bool {
        self.len() == b.len() && self.iter().all(|(k, v)| b.get(k) == Some(v))
    }
}
impl<K: Hash + Eq + Borrow<Q>, V, Q: Hash + Eq + ?Sized> Index<&Q> for IndexMap<K, V> {
    type Output = V;
    #[expect(
        clippy::expect_used,
        reason = "Index requires a reference. Use get or get_mut at untrusted boundaries."
    )]
    fn index(&self, k: &Q) -> &V {
        self.get(k).expect("missing key")
    }
}
impl<K: Hash + Eq + Borrow<Q>, V, Q: Hash + Eq + ?Sized> IndexMut<&Q> for IndexMap<K, V> {
    #[expect(
        clippy::expect_used,
        reason = "Index requires a reference. Use get or get_mut at untrusted boundaries."
    )]
    fn index_mut(&mut self, k: &Q) -> &mut V {
        self.get_mut(k).expect("missing key")
    }
}
impl<K: Hash + Eq + Clone, V> FromIterator<(K, V)> for IndexMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(it: I) -> Self {
        let mut m = Self::new();
        for (k, v) in it {
            m.insert(k, v);
        }
        m
    }
}
impl<K: Hash + Eq + Clone, V, const N: usize> From<[(K, V); N]> for IndexMap<K, V> {
    fn from(a: [(K, V); N]) -> Self {
        a.into_iter().collect()
    }
}
impl<K, V> IntoIterator for IndexMap<K, V> {
    type Item = (K, V);
    type IntoIter = std::vec::IntoIter<Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter()
    }
}
impl<'a, K, V> IntoIterator for &'a IndexMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (K, V)>, fn(&'a (K, V)) -> Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.items.iter().map(refs)
    }
}
impl<'a, K, V> IntoIterator for &'a mut IndexMap<K, V> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = std::iter::Map<std::slice::IterMut<'a, (K, V)>, fn(&'a mut (K, V)) -> Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.items.iter_mut().map(refs_mut)
    }
}
impl<K: Hash + Eq + Clone, V> Extend<(K, V)> for IndexMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, it: I) {
        for (k, v) in it {
            self.insert(k, v);
        }
    }
}
impl<K, V> IndexMap<K, V> {
    pub fn into_keys(self) -> impl Iterator<Item = K> {
        self.items.into_iter().map(|x| x.0)
    }
}
