//! Why candidate primitives were dropped, and why the search for them ended.
use super::model::RejectedFit;
use crate::json::{Encode, IndexMap, Value};
use std::collections::HashSet;

/// Entries kept in `rejected`. The histogram always covers every drop.
const LISTED: usize = 40;

macro_rules! reasons {
    ($($variant:ident => $code:literal,)*) => {
        /// Stable class of a dropped candidate. The prose in `reason` carries the measured values.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Reason {
            $($variant,)*
        }

        impl Reason {
            pub fn code(self) -> &'static str {
                match self {
                    $(Reason::$variant => $code,)*
                }
            }
        }
    };
}

reasons! {
    // Surface fits.
    UndersizedPatch => "undersizedPatch",
    FewInliers => "fewInliers",
    RefinementFailed => "refinementFailed",
    HighResidual => "highResidual",
    NormalSpread => "normalSpread",
    LowContrast => "lowContrast",
    Sliver => "sliver",
    CurvedFacet => "curvedFacet",
    ShortArc => "shortArc",
    ShallowArc => "shallowArc",
    ShortAxis => "shortAxis",
    UncertainFit => "uncertainFit",
    PlaneExplains => "planeExplains",
    LowCoverage => "lowCoverage",
    NoOutline => "noOutline",
    ResidualLayer => "residualLayer",
    // Box assembly, from the earliest failure to the latest.
    TooFewFaces => "tooFewFaces",
    NoMeetingFaces => "noMeetingFaces",
    OffSquare => "offSquare",
    MissingThirdFace => "missingThirdFace",
    CornerGap => "cornerGap",
    ConcaveCorner => "concaveCorner",
    FaceTaken => "faceTaken",
    BoxTooThin => "boxTooThin",
    FaceAreaMismatch => "faceAreaMismatch",
    // Solid candidates.
    AxisDrift => "axisDrift",
    FilledInterior => "filledInterior",
    OtherShape => "otherShape",
    AbruptTurn => "abruptTurn",
}

impl Encode for Reason {
    fn encode(&self) -> Value {
        Value::from(self.code())
    }
}

/// One dropped candidate as the detector or the assembler records it.
#[derive(Clone, Debug)]
pub struct Rejected {
    pub kind: &'static str,
    pub code: Reason,
    pub reason: String,
    pub inliers: usize,
    pub rms: f64,
}

/// Why the search for primitives stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Fewer unassigned points remain than one primitive needs.
    Exhausted,
    /// Consecutive rounds found no connected patch of the minimum size.
    Stalled,
    /// The round budget ran out while candidates were still turning up.
    RoundLimit,
}

impl Encode for StopReason {
    fn encode(&self) -> Value {
        Value::from(match self {
            StopReason::Exhausted => "exhausted",
            StopReason::Stalled => "stalled",
            StopReason::RoundLimit => "roundLimit",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchStop {
    pub reason: StopReason,
    pub rounds: usize,
    /// Working points left unassigned when the search stopped.
    pub remaining_points: usize,
}
crate::json::record!(write SearchStop {
    reason: "reason" field always,
    rounds: "rounds" field always,
    remaining_points: "remainingPoints" field always,
});

/// Count of dropped candidates per primitive kind, then per reason.
pub type Histogram = IndexMap<String, IndexMap<String, usize>>;

pub(super) struct Report {
    pub listed: Vec<RejectedFit>,
    pub count: usize,
    pub histogram: Histogram,
}

pub(super) fn summarize(mut all: Vec<Rejected>) -> Report {
    let count = all.len();
    let histogram = histogram(&all);
    all.sort_by_key(|r| std::cmp::Reverse(r.inliers));
    let listed = select(all)
        .into_iter()
        .map(|r| RejectedFit {
            kind: r.kind.into(),
            code: r.code,
            reason: r.reason,
            inliers: r.inliers,
            rms: r.rms,
        })
        .collect();
    Report { listed, count, histogram }
}

/// Most frequent reasons first within each kind; kinds in a fixed order.
fn histogram(all: &[Rejected]) -> Histogram {
    let mut out = Histogram::new();
    for kind in ["plane", "cylinder", "sphere", "box", "panel"] {
        let mut counts: Vec<(Reason, usize)> = vec![];
        for r in all.iter().filter(|r| r.kind == kind) {
            match counts.iter_mut().find(|(c, _)| *c == r.code) {
                Some((_, n)) => *n += 1,
                None => counts.push((r.code, 1)),
            }
        }
        if counts.is_empty() {
            continue;
        }
        counts.sort_by_key(|(c, n)| (std::cmp::Reverse(*n), *c));
        out.insert(kind.into(), counts.into_iter().map(|(c, n)| (c.code().to_string(), n)).collect());
    }
    out
}

/// Keep the largest example of every reason, then fill with the largest of the rest.
fn select(sorted: Vec<Rejected>) -> Vec<Rejected> {
    if sorted.len() <= LISTED {
        return sorted;
    }
    let mut seen = HashSet::new();
    let mut keep: Vec<bool> = sorted.iter().map(|r| seen.insert(r.code)).collect();
    let mut room = LISTED.saturating_sub(seen.len());
    for k in keep.iter_mut().filter(|k| !**k) {
        if room == 0 {
            break;
        }
        *k = true;
        room -= 1;
    }
    sorted.into_iter().zip(keep).filter(|(_, k)| *k).map(|(r, _)| r).take(LISTED).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drop(kind: &'static str, code: Reason, inliers: usize) -> Rejected {
        Rejected { kind, code, reason: String::new(), inliers, rms: 0. }
    }

    #[test]
    fn histogram_covers_every_drop_and_the_list_shows_every_reason() {
        let mut all: Vec<Rejected> =
            (0..60).map(|i| drop("cylinder", Reason::HighResidual, 100 + i)).collect();
        all.push(drop("cylinder", Reason::ShortArc, 5));
        all.push(drop("plane", Reason::HighResidual, 500));
        all.push(drop("box", Reason::TooFewFaces, 0));
        let r = summarize(all);
        assert_eq!(r.count, 63);
        assert_eq!(r.histogram.values().flat_map(|m| m.values()).sum::<usize>(), 63);
        assert_eq!(r.histogram.keys().collect::<Vec<_>>(), ["plane", "cylinder", "box"]);
        assert_eq!(r.histogram.get("cylinder").unwrap().get("highResidual"), Some(&60));
        assert_eq!(r.listed.len(), LISTED);
        assert_eq!(r.listed[0].inliers, 500);
        assert!(r.listed.iter().any(|e| e.code == Reason::ShortArc));
        assert!(r.listed.iter().any(|e| e.code == Reason::TooFewFaces));
        assert!(r.listed.windows(2).all(|w| w[0].inliers >= w[1].inliers));
    }
}
