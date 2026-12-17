//! Exact 3D nearest-neighbor search for spacing and cloud comparison.

struct KdNode {
    pt: [f32; 3],
    idx: u32,
    axis: u8,
    left: i32,
    right: i32,
}

pub(super) struct KdTree {
    nodes: Vec<KdNode>,
    root: i32,
}

impl KdTree {
    pub(super) fn build(pts: &[[f32; 3]]) -> Self {
        let mut order: Vec<u32> = (0..pts.len() as u32).collect();
        let mut nodes = Vec::with_capacity(pts.len());
        let root = Self::build_rec(pts, &mut order, 0, &mut nodes);
        Self { nodes, root }
    }

    fn build_rec(pts: &[[f32; 3]], slice: &mut [u32], depth: usize, nodes: &mut Vec<KdNode>) -> i32 {
        if slice.is_empty() {
            return -1;
        }
        let axis = depth % 3;
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |&a, &b| pts[a as usize][axis].total_cmp(&pts[b as usize][axis]));
        let idx = slice[mid];
        let my_id = nodes.len() as i32;
        nodes.push(KdNode { pt: pts[idx as usize], idx, axis: axis as u8, left: -1, right: -1 });
        let (left_s, right_s) = slice.split_at_mut(mid);
        let left = Self::build_rec(pts, left_s, depth + 1, nodes);
        let right = Self::build_rec(pts, &mut right_s[1..], depth + 1, nodes);
        nodes[my_id as usize].left = left;
        nodes[my_id as usize].right = right;
        my_id
    }

    pub(super) fn nearest_sq(&self, q: [f32; 3], exclude_idx: Option<u32>) -> (u32, f32) {
        let mut best_idx = 0u32;
        let mut best_d2 = f32::INFINITY;
        if self.root < 0 {
            return (best_idx, best_d2);
        }
        let mut stack = [0i32; 96];
        let mut sp = 0usize;
        stack[sp] = self.root;
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let nid = stack[sp];
            if nid < 0 {
                continue;
            }
            let n = &self.nodes[nid as usize];
            if exclude_idx != Some(n.idx) {
                let dx = q[0] - n.pt[0];
                let dy = q[1] - n.pt[1];
                let dz = q[2] - n.pt[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = n.idx;
                }
            }
            let diff = q[n.axis as usize] - n.pt[n.axis as usize];
            let (near, far) = if diff <= 0.0 { (n.left, n.right) } else { (n.right, n.left) };
            if far >= 0 && diff * diff < best_d2 && sp < stack.len() {
                stack[sp] = far;
                sp += 1;
            }
            if near >= 0 && sp < stack.len() {
                stack[sp] = near;
                sp += 1;
            }
        }
        (best_idx, best_d2)
    }
}
