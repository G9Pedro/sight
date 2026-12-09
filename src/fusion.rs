use crate::auto_types::{IngestedPacket, SparseModel};

pub fn fuse_multimodal(_packet: &IngestedPacket, _model: &mut SparseModel) -> Result<(), String> {
    Err("fusion: not implemented".into())
}
