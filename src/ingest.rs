use crate::auto_types::{AutoArgs, IngestedPacket};

pub fn ingest_packet(_args: &AutoArgs) -> Result<IngestedPacket, String> {
    Err("ingest: not implemented".into())
}
