use crate::auto_types::{AutoDimension, AutoElement, DenseCloud, IngestedPacket, SparseModel};

pub fn measure_model(_packet: &IngestedPacket, _model: &SparseModel, _cloud: &DenseCloud) -> Result<(Vec<AutoElement>, Vec<AutoDimension>), String> {
    Err("measure: not implemented".into())
}
