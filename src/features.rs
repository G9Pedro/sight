use crate::auto_types::{FeatureSet, IngestedPacket, MatchPair};

pub fn extract_and_match(_packet: &IngestedPacket) -> Result<(Vec<FeatureSet>, Vec<MatchPair>), String> {
    Err("features: not implemented".into())
}
