use crate::auto_types::{DenseCloud, IngestedPacket, SparseModel, VisualHull};

pub fn solve_silhouette_poses_and_hull(_packet: &IngestedPacket, _model: &mut SparseModel, _dense: Option<&DenseCloud>) -> Result<Option<VisualHull>, String> {
    Err("hull: not implemented".into())
}
