use crate::auto_types::{IngestedPacket, SparseModel};

pub fn bundle_adjust(_packet: &IngestedPacket, _model: &mut SparseModel) -> Result<(), String> {
    Err("ba: not implemented".into())
}
