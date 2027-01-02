//! Which parameters are solved directly, which points are eliminated, and how they couple.
use super::factor::Node;
use super::lens::LENS_TERMS;
use super::small::median;
use super::Graph;
use crate::geom::{norm, sub};
use crate::linalg::direct::{SparseSym, Symbolic};
use std::collections::HashSet;
use std::sync::Arc;

pub(super) const NONE: usize = usize::MAX;

#[derive(Clone, Copy, Debug)]
pub(super) struct Block {
    pub node: Node,
    pub start: usize,
    pub len: usize,
}

/// An eliminated point and what observes it.
#[derive(Clone, Debug)]
pub(super) struct Landmark {
    pub point: usize,
    pub tracks: Vec<usize>,
    pub factors: Vec<usize>,
    /// Ascending blocks coupled to the point.
    pub blocks: Vec<usize>,
    /// Offset of each block's rows in the point's coupling.
    pub offsets: Vec<usize>,
    pub width: usize,
}

pub(super) struct Layout {
    pub n: usize,
    pub blocks: Vec<Block>,
    pub camera: Vec<usize>,
    pub lens: Vec<usize>,
    pub var: Vec<usize>,
    /// Block of a point kept in the direct system.
    pub point: Vec<usize>,
    /// Index into `landmarks` of an eliminated point.
    pub landmark_of: Vec<usize>,
    pub landmarks: Vec<Landmark>,
    /// Tracks and factors handled outside any landmark.
    pub tracks: Vec<usize>,
    pub factors: Vec<usize>,
    /// Free terms of each lens group.
    pub terms: Vec<Vec<usize>>,
    /// Typical distance between cameras and points.
    pub depth: f64,
    pub cells: Cells,
}

/// The nodes a factor depends on, with the free lens groups of its cameras.
pub(super) fn nodes_of(g: &Graph, f: usize) -> Vec<Node> {
    let mut nodes = g.factors[f].measure.nodes().to_vec();
    let lenses: Vec<Node> = nodes
        .iter()
        .filter_map(|n| match *n {
            Node::Camera(c) => Some(g.state.group_of(c)),
            _ => None,
        })
        .filter(|&l| !g.state.groups[l].is_fixed())
        .map(Node::Lens)
        .collect();
    nodes.extend(lenses);
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

impl Layout {
    pub fn new(g: &Graph) -> Layout {
        let s = &g.state;
        let mut by_point: Vec<Vec<usize>> = vec![vec![]; s.points.len()];
        let mut seen_by = vec![false; s.cameras.len()];
        let mut lens_used = vec![false; s.groups.len()];
        for (i, t) in g.tracks().iter().enumerate() {
            if g.classes[t.class].active && !g.seen(t).is_empty() {
                by_point[t.point].push(i);
                for o in g.seen(t) {
                    seen_by[o.camera as usize] = true;
                    lens_used[s.group_of(o.camera as usize)] = true;
                }
            }
        }
        let mut var_used = vec![false; s.vars.len()];
        let mut promoted = vec![false; s.points.len()];
        let mut owned: Vec<Vec<usize>> = vec![vec![]; s.points.len()];
        let mut loose = vec![];
        for (i, _) in g.factors.iter().enumerate().filter(|(_, f)| f.active) {
            let nodes = nodes_of(g, i);
            let points: Vec<usize> =
                nodes.iter().filter_map(|n| if let Node::Point(p) = n { Some(*p) } else { None }).collect();
            for n in &nodes {
                match *n {
                    Node::Camera(c) => seen_by[c] = true,
                    Node::Lens(l) => lens_used[l] = true,
                    Node::Var(v) => var_used[v] = true,
                    Node::Point(_) => {}
                }
            }
            match points[..] {
                [p] => owned[p].push(i),
                _ => {
                    points.iter().for_each(|&p| promoted[p] = true);
                    loose.push(i);
                }
            }
        }

        let mut blocks = vec![];
        let mut n = 0;
        let mut push = |node, len| {
            blocks.push(Block { node, start: n, len });
            n += len;
            blocks.len() - 1
        };
        let camera: Vec<usize> = (0..s.cameras.len())
            .map(|c| if seen_by[c] && !s.cameras[c].fixed { push(Node::Camera(c), 6) } else { NONE })
            .collect();
        let point: Vec<usize> =
            (0..s.points.len()).map(|p| if promoted[p] { push(Node::Point(p), 3) } else { NONE }).collect();
        let var: Vec<usize> = (0..s.vars.len())
            .map(|v| {
                let len = s.vars[v].value.len();
                if var_used[v] && !s.vars[v].fixed && len > 0 {
                    push(Node::Var(v), len)
                } else {
                    NONE
                }
            })
            .collect();
        let terms: Vec<Vec<usize>> = s
            .groups
            .iter()
            .zip(&lens_used)
            .map(|(l, &used)| (0..LENS_TERMS).filter(|&k| used && l.free[k]).collect())
            .collect();
        let lens: Vec<usize> = (0..s.groups.len())
            .map(|l| if terms[l].is_empty() { NONE } else { push(Node::Lens(l), terms[l].len()) })
            .collect();

        let mut layout = Layout {
            n,
            blocks,
            camera,
            lens,
            var,
            point,
            landmark_of: vec![NONE; s.points.len()],
            landmarks: vec![],
            tracks: vec![],
            factors: loose,
            terms,
            depth: depth(g),
            cells: Cells::default(),
        };
        for (p, (tracks, factors)) in by_point.into_iter().zip(owned).enumerate() {
            if tracks.is_empty() && factors.is_empty() {
                continue;
            }
            if promoted[p] {
                layout.tracks.extend(tracks);
                layout.factors.extend(factors);
                continue;
            }
            let mut touched = vec![];
            for &t in &tracks {
                for o in g.seen(&g.tracks()[t]) {
                    touched.extend(layout.sighting_blocks(g, o.camera as usize));
                }
            }
            for &f in &factors {
                touched.extend(nodes_of(g, f).into_iter().map(|n| layout.block(n)));
            }
            touched.retain(|&b| b != NONE);
            touched.sort_unstable();
            touched.dedup();
            let mut width = 0;
            let offsets = touched
                .iter()
                .map(|&b| {
                    width += layout.blocks[b].len;
                    width - layout.blocks[b].len
                })
                .collect();
            layout.landmark_of[p] = layout.landmarks.len();
            layout.landmarks.push(Landmark { point: p, tracks, factors, blocks: touched, offsets, width });
        }
        layout.cells = Cells::new(&layout, g);
        layout
    }

    pub fn block(&self, n: Node) -> usize {
        match n {
            Node::Camera(i) => self.camera[i],
            Node::Lens(i) => self.lens[i],
            Node::Point(i) => self.point[i],
            Node::Var(i) => self.var[i],
        }
    }

    pub fn sighting_blocks(&self, g: &Graph, cam: usize) -> [usize; 2] {
        [self.camera[cam], self.lens[g.state.group_of(cam)]]
    }

    /// (column, row) pairs of a landmark's coupling.
    pub fn columns<'a>(&'a self, l: &'a Landmark) -> impl Iterator<Item = usize> + 'a {
        l.blocks.iter().flat_map(|&b| {
            let b = self.blocks[b];
            b.start..b.start + b.len
        })
    }
}

fn depth(g: &Graph) -> f64 {
    let step = (g.tracks().len() / 2000).max(1);
    let d = median(
        g.tracks()
            .iter()
            .step_by(step)
            .filter_map(|t| {
                let o = g.seen(t).first()?;
                Some(norm(&sub(&g.state.points[t.point], &g.state.cameras[o.camera as usize].center)))
            })
            .collect(),
    );
    if d > 0. {
        d
    } else {
        1.
    }
}

/// Dense storage for every coupled pair of blocks, and where each lands in the sparse matrix.
#[derive(Default)]
pub(super) struct Cells {
    /// Per block, the ascending blocks at or after it and their offsets.
    rows: Vec<Vec<(usize, usize)>>,
    pub size: usize,
    /// For each stored value, its index in the sparse matrix or NONE.
    target: Vec<usize>,
    pub pattern: Option<(SparseSym, Arc<Symbolic>)>,
}

impl Cells {
    fn new(l: &Layout, g: &Graph) -> Cells {
        let mut rows: Vec<Vec<usize>> = (0..l.blocks.len()).map(|b| vec![b]).collect();
        let mut clique = |set: &mut Vec<usize>| {
            set.retain(|&b| b != NONE);
            set.sort_unstable();
            set.dedup();
            for (i, &a) in set.iter().enumerate() {
                rows[a].extend_from_slice(&set[i + 1..]);
            }
        };
        let mut known: HashSet<&[usize]> = HashSet::new();
        for m in &l.landmarks {
            if known.insert(&m.blocks) {
                clique(&mut m.blocks.clone());
            }
        }
        for &t in &l.tracks {
            let t = &g.tracks()[t];
            for o in g.seen(t) {
                let [c, lens] = l.sighting_blocks(g, o.camera as usize);
                clique(&mut vec![c, lens, l.point[t.point]]);
            }
        }
        for &f in &l.factors {
            clique(&mut nodes_of(g, f).into_iter().map(|n| l.block(n)).collect());
        }
        let mut size = 0;
        let mut triplets = vec![];
        let mut order = vec![];
        let rows: Vec<Vec<(usize, usize)>> = rows
            .into_iter()
            .enumerate()
            .map(|(a, mut r)| {
                r.sort_unstable();
                r.dedup();
                let ba = l.blocks[a];
                r.into_iter()
                    .map(|b| {
                        let bb = l.blocks[b];
                        let at = size;
                        for i in 0..ba.len {
                            for j in 0..bb.len {
                                if a == b && j < i {
                                    order.push(None);
                                } else {
                                    triplets.push((bb.start + j, ba.start + i, 0.));
                                    order.push(Some((ba.start + i, bb.start + j)));
                                }
                            }
                        }
                        size += ba.len * bb.len;
                        (b, at)
                    })
                    .collect()
            })
            .collect();
        let a = SparseSym::from_triplets(l.n, &triplets);
        let mut base = Vec::with_capacity(l.n);
        let mut k = 0;
        for j in 0..l.n {
            base.push(k);
            k += a.column(j).0.len();
        }
        let target = order
            .into_iter()
            .map(|o| match o {
                Some((col, row)) => base[col] + a.column(col).0.binary_search(&row).unwrap_or(0),
                None => NONE,
            })
            .collect();
        let sym = Arc::new(Symbolic::new(&a));
        Cells { rows, size, target, pattern: Some((a, sym)) }
    }

    /// Offset of the cell for blocks `a <= b`. Cell (i, j) is at `i * len(b) + j`.
    #[inline]
    pub fn at(&self, a: usize, b: usize) -> usize {
        let r = &self.rows[a];
        match r.binary_search_by_key(&b, |e| e.0) {
            Ok(k) => r[k].1,
            Err(_) => NONE,
        }
    }

    /// xᵀ A x over stored cells.
    pub fn quad(&self, blocks: &[Block], cells: &[f64], x: &[f64]) -> f64 {
        let mut sum = 0.;
        for (a, row) in self.rows.iter().enumerate() {
            let ba = blocks[a];
            for &(b, at) in row {
                let bb = blocks[b];
                for i in 0..ba.len {
                    let xi = x[ba.start + i];
                    let cell = &cells[at + i * bb.len..at + (i + 1) * bb.len];
                    let from = if a == b { i } else { 0 };
                    let part: f64 = (from..bb.len).map(|j| cell[j] * x[bb.start + j]).sum();
                    sum += 2. * xi * part;
                    if a == b {
                        sum -= xi * xi * cell[i];
                    }
                }
            }
        }
        sum
    }

    pub fn matrix(&self, values: &[f64]) -> Option<(SparseSym, Arc<Symbolic>)> {
        let (p, sym) = self.pattern.as_ref()?;
        let mut a = p.clone();
        let out = a.values_mut();
        for (&t, &v) in self.target.iter().zip(values) {
            if t != NONE {
                out[t] = v;
            }
        }
        Some((a, sym.clone()))
    }
}
