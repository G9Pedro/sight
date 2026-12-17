//! DJI DVTM WM169 product schema, ClipMeta and FrameMetaOfIMU.
//! Field numbers follow dvtm_wm169.proto and dvtm_library.proto.
//! Unknown schemas cannot safely share these device-specific field numbers.
use super::{check, R};

#[derive(Default, Debug)]
pub struct Dji {
    pub focal_pixels: Option<f32>,
    /// Raw SensorFrameReadOutTime. No conversion without a confirmed timebase.
    pub readout_ticks: Option<u64>,
    pub imu_rate_hz: Option<u64>,
    pub attitudes: Vec<AttitudePacket>,
}
#[derive(Debug)]
pub struct AttitudePacket {
    pub pts: f64,
    pub timestamp: Option<u64>,
    pub vsync: Option<u64>,
    pub offset: Option<f32>,
    pub wxyz: Vec<[f32; 4]>,
}

fn take<'a>(s: &mut &'a [u8], n: usize) -> R<&'a [u8]> {
    let (v, tail) = s.split_at_checked(n).ok_or("truncated DJI field")?;
    *s = tail;
    Ok(v)
}
fn integer(s: &mut &[u8]) -> R<u64> {
    let mut v = 0;
    for i in 0..10 {
        let x = take(s, 1)?[0];
        check(i < 9 || x < 2, "DVTM integer overflow")?;
        v |= ((x & 127) as u64) << (7 * i);
        if x < 128 {
            return Ok(v);
        }
    }
    Err("unterminated DVTM integer".into())
}
enum Field<'a> {
    Int(u64),
    Float(f32),
    Message(&'a [u8]),
    Other,
}
fn fields<'a>(mut s: &'a [u8], mut f: impl FnMut(u64, Field<'a>) -> R<()>) -> R<()> {
    let mut n = 0;
    while !s.is_empty() {
        n += 1;
        check(n <= 65536, "too many DVTM fields")?;
        let tag = integer(&mut s)?;
        check((8..=u32::MAX as u64).contains(&tag), "invalid DVTM tag")?;
        let v = match tag & 7 {
            0 => Field::Int(integer(&mut s)?),
            1 => {
                take(&mut s, 8)?;
                Field::Other
            }
            2 => {
                let len = usize::try_from(integer(&mut s)?).map_err(|_| "DVTM field length overflow")?;
                Field::Message(take(&mut s, len)?)
            }
            5 => Field::Float(f32::from_le_bytes(super::bytes(take(&mut s, 4)?, 0)?)),
            _ => return Err("unsupported DVTM wire type".into()),
        };
        f(tag >> 3, v)?;
    }
    Ok(())
}
fn message<'a>(mut data: &'a [u8], path: &[u64]) -> R<Option<&'a [u8]>> {
    for &key in path {
        let mut found = None;
        fields(data, |k, val| {
            if k == key {
                if let Field::Message(v) = val {
                    found = Some(v)
                }
            }
            Ok(())
        })?;
        let Some(value) = found else { return Ok(None) };
        data = value;
    }
    Ok(Some(data))
}
pub(super) fn packet(data: &[u8], pts: f64, dji: &mut Option<Dji>) -> R<()> {
    if let Some(name) = message(data, &[1, 1, 1])? {
        let name = super::telemetry::string(name).to_ascii_lowercase();
        check(
            matches!(name.as_str(), "dvtm_wm169.proto" | "wm169.proto"),
            "unsupported DJI DVTM product schema",
        )?;
        *dji = Some(Dji::default());
    }
    let out = dji.as_mut().ok_or("missing DJI WM169 schema declaration")?;
    for id in [4, 8, 10] {
        if let Some(v) = message(data, &[1, id])? {
            fields(v, |k, value| {
                match (id, k, value) {
                    (4, 1, Field::Int(n)) => out.readout_ticks = Some(n),
                    (8, 1, Field::Float(x)) if x.is_finite() && x > 0. => out.focal_pixels = Some(x),
                    (10, 1, Field::Int(n)) if n > 0 => out.imu_rate_hz = Some(n),
                    _ => (),
                }
                Ok(())
            })?
        }
    }
    if let Some(v) = message(data, &[3, 3, 2])? {
        let mut p = AttitudePacket { pts, timestamp: None, vsync: None, offset: None, wxyz: vec![] };
        fields(v, |k, value| {
            match (k, value) {
                (1, Field::Int(t)) => p.timestamp = Some(t),
                (2, Field::Int(t)) => p.vsync = Some(t),
                (4, Field::Float(x)) if x.is_finite() => p.offset = Some(x),
                (3, Field::Message(quat)) => {
                    let mut q = [0.; 4];
                    fields(quat, |k, val| {
                        if let (1..=4, Field::Float(v)) = (k, val) {
                            q[k as usize - 1] = v
                        }
                        Ok(())
                    })?;
                    let norm = q.iter().map(|v| v * v).sum::<f32>();
                    check((0.98..=1.02).contains(&norm), "invalid DJI attitude quaternion")?;
                    p.wxyz.push(q)
                }
                _ => (),
            }
            Ok(())
        })?;
        check(out.attitudes.len() < 500_000, "excessive DJI packets")?;
        out.attitudes.push(p);
    }
    Ok(())
}
