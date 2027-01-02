//! What the graph estimates.
use super::factor::Node;
use super::lens::LensGroup;
use crate::fusion::control::Lens;
use crate::geom::{add, cross, mul3, mv3, rodrigues, sub, tr3, M3, V2, V3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub center: V3,
    pub r_w2c: M3,
    /// Index into `State::lenses`.
    pub lens: usize,
    pub fixed: bool,
}

impl Pose {
    pub fn to_camera(&self, x: &V3) -> V3 {
        mv3(&self.r_w2c, &sub(x, &self.center))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupedLens {
    pub base: Lens,
    /// Index into `State::groups`.
    pub group: usize,
    current: Lens,
}

/// Parameters of anything else, such as a shared offset or a primitive's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Var {
    pub name: String,
    pub value: Vec<f64>,
    pub fixed: bool,
    /// Size of a typical change, which scales numerical differences.
    pub scale: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub groups: Vec<LensGroup>,
    pub lenses: Vec<GroupedLens>,
    pub cameras: Vec<Pose>,
    pub points: Vec<V3>,
    pub vars: Vec<Var>,
}

impl State {
    pub fn add_lens(&mut self, base: Lens, group: usize) -> usize {
        let current = self.groups.get(group).map_or(base, |g| g.apply(&base));
        self.lenses.push(GroupedLens { base, group, current });
        self.lenses.len() - 1
    }

    pub fn add_point(&mut self, x: V3) -> usize {
        self.points.push(x);
        self.points.len() - 1
    }

    pub fn add_var(&mut self, name: &str, value: Vec<f64>, scale: f64) -> usize {
        self.vars.push(Var { name: name.into(), value, fixed: false, scale });
        self.vars.len() - 1
    }

    pub fn lens(&self, i: usize) -> &Lens {
        &self.lenses[i].current
    }

    pub fn camera_lens(&self, cam: usize) -> &Lens {
        self.lens(self.cameras[cam].lens)
    }

    pub fn project(&self, cam: usize, x: &V3) -> Option<V2> {
        self.camera_lens(cam).project(&self.cameras[cam].to_camera(x)).map(|p| p.0)
    }

    /// Unit direction in the world of the ray through pixel `px`.
    pub fn ray(&self, cam: usize, px: &V2) -> Option<V3> {
        Some(mv3(&tr3(&self.cameras[cam].r_w2c), &self.camera_lens(cam).ray(px)?))
    }

    pub(super) fn has(&self, n: Node) -> bool {
        match n {
            Node::Camera(i) => i < self.cameras.len(),
            Node::Lens(i) => i < self.groups.len(),
            Node::Point(i) => i < self.points.len(),
            Node::Var(i) => i < self.vars.len(),
        }
    }

    pub fn group_of(&self, cam: usize) -> usize {
        self.lenses[self.cameras[cam].lens].group
    }

    pub(super) fn refresh_group(&mut self, group: usize) {
        let g = self.groups[group];
        for l in self.lenses.iter_mut().filter(|l| l.group == group) {
            l.current = g.apply(&l.base);
        }
    }

    pub(super) fn group_within_bounds(&self, group: usize) -> bool {
        self.lenses.iter().filter(|l| l.group == group).all(|l| self.groups[group].within_bounds(&l.base))
    }

    pub(super) fn move_camera(&mut self, cam: usize, d: &[f64]) {
        let c = &mut self.cameras[cam];
        c.r_w2c = mul3(&c.r_w2c, &rodrigues(&[-d[0], -d[1], -d[2]]));
        c.center = add(&c.center, &[d[3], d[4], d[5]], 1.);
    }
}

/// d(camera point)/d(pose) for a point offset from the centre by `d`. The camera-to-world
/// rotation moves as R' = exp(r) R and the centre as c' = c + t, both in world axes.
pub(super) fn pose_jacobian(r: &M3, d: &V3) -> [[f64; 6]; 3] {
    let mut j = [[0.; 6]; 3];
    for (i, row) in j.iter_mut().enumerate() {
        let axis = [r[3 * i], r[3 * i + 1], r[3 * i + 2]];
        let rot = cross(&axis, d);
        for k in 0..3 {
            row[k] = rot[k];
            row[3 + k] = -axis[k];
        }
    }
    j
}
