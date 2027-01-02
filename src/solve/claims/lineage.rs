//! Source ancestry. Ids compare without case or URL spelling, and `/` nests:
//! `survey:x/tile:1` shares lineage with `survey:x`.
use crate::problem::Compiled;
use crate::scene::Scene;

fn normalize(id: &str) -> String {
    let mut s = id.trim().to_lowercase();
    if let Some(i) = s.find("://") {
        let scheme = &s[..i];
        if matches!(scheme, "http" | "https" | "s3" | "file") {
            s = s[i + 3..].to_string();
            if let Some(rest) = s.strip_prefix("www.") {
                s = rest.to_string();
            }
            if let Some(i) = s.find('#') {
                s.truncate(i);
            }
        }
    }
    s.trim_end_matches('/').to_string()
}

pub(super) fn is_blank(id: &str) -> bool {
    normalize(id).is_empty()
}

fn overlaps(a: &str, b: &str) -> bool {
    let nested = |child: &str, parent: &str| child.strip_prefix(parent).is_some_and(|r| r.starts_with('/'));
    a == b || nested(a, b) || nested(b, a)
}

/// Catalog objects behind a compiled source such as "iso-20ft.length = 6.058 m (...)".
fn catalog_objects(source: &str) -> impl Iterator<Item = String> + '_ {
    source.split(" x ").filter_map(|part| {
        let (key, _) = part.split_once(" = ")?;
        key.rsplit_once('.').map(|(id, _)| id.to_string())
    })
}

pub(super) struct Lineage(Vec<String>);

impl Lineage {
    /// Declared ancestry plus every source the scene itself names.
    pub fn of_fit(scene: &Scene, c: &Compiled, declared: &[String]) -> Self {
        let mut ids: Vec<String> = declared.to_vec();
        ids.extend(scene.control.iter().filter_map(|k| k.source.clone()));
        ids.extend(scene.datums.keys().cloned());
        ids.extend(scene.views.values().filter_map(|v| v.video.clone()));
        let stated = c
            .bars
            .iter()
            .map(|b| &b.source)
            .chain(c.rects.iter().map(|r| &r.source))
            .chain(c.circles.iter().filter_map(|x| x.source.as_ref()))
            .chain(c.cylinders.iter().filter_map(|x| x.source.as_ref()))
            .chain(c.bays.iter().filter_map(|x| x.source.as_ref()));
        ids.extend(stated.flat_map(|s| catalog_objects(s)));
        Self(ids.iter().map(|id| normalize(id)).filter(|id| !id.is_empty()).collect())
    }

    pub fn shared<'a>(&self, other: &'a [String]) -> Option<&'a str> {
        other
            .iter()
            .find(|id| {
                let id = normalize(id);
                self.0.iter().any(|used| overlaps(used, &id))
            })
            .map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spelling_and_nesting_do_not_hide_a_shared_source() {
        let fit = Lineage(["Survey:X", "https://www.example.com/a/"].map(normalize).to_vec());
        for id in ["survey:x", " survey:x/tile:1 ", "http://example.com/a#top"] {
            assert!(fit.shared(&[id.into()]).is_some(), "{id}");
        }
        for id in ["survey:xy", "survey", "tape:1"] {
            assert!(fit.shared(&[id.into()]).is_none(), "{id}");
        }
    }

    #[test]
    fn catalog_dimensions_used_for_scale_join_the_fit_lineage() {
        let source = "given x iso-20ft.length = 6.058 m (standard)";
        assert_eq!(catalog_objects(source).collect::<Vec<_>>(), ["iso-20ft"]);
    }
}
