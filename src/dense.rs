use crate::auto_types::{DenseCloud, IngestedPacket, SparseModel};

pub fn reconstruct_dense(_packet: &IngestedPacket, _model: &SparseModel) -> Result<DenseCloud, String> {
    Err("dense: not implemented".into())
}
