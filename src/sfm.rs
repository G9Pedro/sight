use crate::auto_types::{FeatureSet, IngestedPacket, MatchPair, SparseModel};

pub fn reconstruct_sparse(_packet: &IngestedPacket, _features: &[FeatureSet], _matches: &[MatchPair]) -> Result<SparseModel, String> {
    Err("sfm: not implemented".into())
}
