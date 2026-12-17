//! Sensor values retain their source order and units. Packet timing does not
//! establish IMU to exposure synchronization or camera-axis alignment.
use super::*;
#[derive(Clone, Debug)]
pub struct MotionSample {
    pub time: f64,
    pub value: [f64; 3],
    pub units: String,
    pub orientation: Option<String>,
}
#[derive(Debug)]
pub struct MetadataValue {
    pub time: f64,
    pub key: String,
    pub value: Vec<u8>,
}
#[derive(Default, Debug)]
pub struct Telemetry {
    pub dji: Option<Dji>,
    pub gyro: Vec<MotionSample>,
    pub accel: Vec<MotionSample>,
    pub fields: Vec<MetadataValue>,
    pub unsupported: Vec<String>,
}
impl Telemetry {
    /// Mean camera-frame specific force over a caller-confirmed stationary
    /// interval. A motionless accelerometer points up. Constant acceleration
    /// cannot be distinguished from gravity by IMU samples alone.
    /// `axes` maps the recorded accelerometer order into camera coordinates.
    pub fn stationary_up(&self, start: f64, end: f64, axes: [f64; 9]) -> R<[f64; 3]> {
        use crate::geom::{cross, dot, mv3, norm, row};
        check(
            start.is_finite() && end.is_finite() && end - start >= 0.5,
            "need at least half a second at rest",
        )?;
        let [a, b, c] = [row(&axes, 0), row(&axes, 1), row(&axes, 2)];
        check(
            [a, b, c].iter().all(|v| (norm(v) - 1.).abs() < 1e-6)
                && (dot(&cross(&a, &b), &c) - 1.).abs() < 1e-6,
            "expected accelerometer-to-camera rotation",
        )?;
        fn window(samples: &[MotionSample], start: f64, end: f64) -> R<&[MotionSample]> {
            check(
                samples.iter().all(|s| s.time.is_finite())
                    && samples.windows(2).all(|w| w[0].time < w[1].time),
                "ambiguous sensor timeline",
            )?;
            let w = &samples
                [samples.partition_point(|s| s.time < start)..samples.partition_point(|s| s.time <= end)];
            check(
                w.len() >= 10
                    && w[0].time - start <= 0.05
                    && end - w[w.len() - 1].time <= 0.05
                    && w.windows(2).all(|p| p[1].time - p[0].time <= 0.05)
                    && w.iter().all(|s| s.orientation == w[0].orientation),
                "incomplete sensor coverage or inconsistent axes",
            )?;
            Ok(w)
        }
        let gyro = window(&self.gyro, start, end)?;
        check(
            gyro.iter().all(|s| s.units == "rad/s" && norm(&s.value) <= 0.03),
            "rotation or unknown gyro units",
        )?;
        let accel = window(&self.accel, start, end)?;
        let mut mean = [0.; 3];
        for s in accel {
            check(matches!(s.units.as_str(), "m/s²" | "m/s2" | "m/s^2"), "unknown acceleration units")?;
            for (sum, x) in mean.iter_mut().zip(s.value) {
                *sum += x;
            }
        }
        mean = mean.map(|v| v / accel.len() as f64);
        let g = norm(&mean);
        check(
            (9.5..=10.1).contains(&g)
                && accel.iter().all(|s| norm(&crate::geom::sub(&s.value, &mean)) <= 0.35),
            "acceleration inconsistent with rest",
        )?;
        Ok(mv3(&axes, &mean.map(|x| x / g)))
    }

    pub fn summary(&self) -> String {
        format!("{} gyro and {} acceleration samples (packet-interpolated timestamps), {} metadata fields, {} DJI attitude packets, unsupported tracks {:?}.",self.gyro.len(),self.accel.len(),self.fields.len(),self.dji.as_ref().map_or(0,|d|d.attitudes.len()),self.unsupported)
    }
    fn field(&mut self, time: f64, key: String, value: &[u8]) -> R<()> {
        check(self.fields.len() < 100_000, "too many metadata fields")?;
        self.fields.push(MetadataValue { time, key, value: value.to_vec() });
        Ok(())
    }
}
pub(super) fn string(s: &[u8]) -> String {
    String::from_utf8_lossy(s).trim_matches('\0').trim().to_owned()
}
fn numbers(ty: u8, v: &[u8]) -> R<Vec<f64>> {
    let width = match ty {
        b'b' | b'B' => 1,
        b's' | b'S' => 2,
        b'l' | b'L' | b'f' => 4,
        b'd' => 8,
        _ => return Err("unsupported GPMF scalar".into()),
    };
    check(v.len() % width == 0 && v.len() <= 64, "invalid GPMF vector")?;
    v.chunks_exact(width)
        .map(|a| {
            let x = match ty {
                b'b' => a[0] as i8 as f64,
                b'B' => a[0] as f64,
                b's' => u16at(a, 0)? as i16 as f64,
                b'S' => u16at(a, 0)? as f64,
                b'l' => num(a, 0)? as i32 as f64,
                b'L' => num(a, 0)? as f64,
                b'f' => f32::from_be_bytes(bytes(a, 0)?) as f64,
                _ => f64::from_be_bytes(bytes(a, 0)?),
            };
            check(x.is_finite(), "non-finite GPMF scalar")?;
            Ok(x)
        })
        .collect()
}
fn gpmf(mut s: &[u8], sample: &Sample, out: &mut Telemetry, depth: usize) -> R<()> {
    check(depth <= 8, "excessive GPMF nesting")?;
    let mut scale = vec![1.];
    let mut units = String::new();
    let mut orientation = None;
    while !s.is_empty() {
        let key = bytes::<4>(s, 0)?;
        let ty = bytes::<1>(s, 4)?[0];
        let stride = bytes::<1>(s, 5)?[0] as usize;
        let n = u16at(s, 6)? as usize;
        let len = stride * n;
        let data = s.get(8..8 + len).ok_or("truncated GPMF record")?;
        s = s.get(8 + len.next_multiple_of(4)..).ok_or("short GPMF padding")?;
        if ty == 0 {
            gpmf(data, sample, out, depth + 1)?;
            continue;
        }
        match &key {
            b"SCAL" => {
                scale = numbers(ty, data)?;
                check(!scale.contains(&0.), "zero GPMF scale")?
            }
            b"SIUN" | b"UNIT" => {
                check(len < 256, "oversized GPMF unit")?;
                // GoPro uses the Latin-1 superscript two in its SI unit tag.
                units = if data.strip_suffix(&[0]).unwrap_or(data) == b"m/s\xb2" {
                    "m/s²".to_owned()
                } else {
                    string(data)
                }
            }
            b"ORIN" => {
                check(len <= 16, "invalid GPMF orientation")?;
                orientation = Some(string(data))
            }
            b"GYRO" | b"ACCL" => {
                check(stride > 0 && matches!(scale.len(), 1 | 3), "invalid GPMF motion scale")?;
                let list = if &key == b"GYRO" { &mut out.gyro } else { &mut out.accel };
                check(list.len() + n <= 500_000, "too many IMU samples")?;
                for (i, v) in data.chunks_exact(stride).enumerate() {
                    let values = numbers(ty, v)?;
                    check(values.len() == 3, "expected 3-axis sensor")?;
                    let value = std::array::from_fn(|j| values[j] / scale[j % scale.len()]);
                    check(value.iter().all(|v| v.is_finite()), "invalid scaled motion")?;
                    list.push(MotionSample {
                        time: sample.pts + sample.duration * i as f64 / n as f64,
                        value,
                        units: units.clone(),
                        orientation: orientation.clone(),
                    })
                }
            }
            b"FOVL" | b"LENS" | b"STMP" | b"SHUT" | b"CORI" | b"GRAV" | b"FOVS" | b"FOCL" => {
                out.field(sample.pts, string(&key), data)?
            }
            _ => (),
        }
    }
    Ok(())
}
fn subtitle(s: &[u8], time: f64, out: &mut Telemetry) -> R<()> {
    let n = u16at(s, 0)? as usize;
    let text = std::str::from_utf8(s.get(2..2 + n).ok_or("short timed text")?)
        .map_err(|_| "unsupported timed text encoding")?;
    for part in text.split('[').skip(1) {
        let Some((k, v)) = part.split_once(']').and_then(|(s, _)| s.split_once(':')) else {
            continue;
        };
        if matches!(
            k.trim(),
            "iso"
                | "shutter"
                | "fnum"
                | "focal_len"
                | "latitude"
                | "longitude"
                | "rel_alt"
                | "abs_alt"
                | "gb_yaw"
                | "gb_pitch"
                | "gb_roll"
        ) {
            out.field(time, k.trim().into(), v.trim().as_bytes())?
        }
    }
    Ok(())
}
fn apple_keys(config: &[u8]) -> R<std::collections::BTreeMap<[u8; 4], String>> {
    let mut keys = std::collections::BTreeMap::new();
    for (id, desc) in boxes(get(config.get(8..).ok_or("short mebx")?, b"keys")?)? {
        let key = get(desc, b"keyd")?;
        check(key.len() >= 4 && key.len() <= 512, "invalid QuickTime key")?;
        keys.insert(id, format!("{}:{}", string(&key[..4]), string(&key[4..])));
    }
    Ok(keys)
}
impl<T: Read + Seek> Movie<T> {
    /// Decode supported timed tracks. Unknown vendor keys stay opaque.
    pub fn telemetry(&mut self) -> R<Telemetry> {
        let mut out = Telemetry::default();
        let mut budget = LIMIT;
        for track in &self.metadata {
            let keys = if &track.codec == b"mebx" { Some(apple_keys(&track.config)?) } else { None };
            if !matches!(&track.codec, b"gpmd" | b"tx3g" | b"text" | b"mebx" | b"djmd") {
                out.unsupported.push(string(&track.codec));
                continue;
            }
            for sample in &track.samples {
                if sample.size == 0 {
                    continue;
                }
                budget = budget.checked_sub(sample.size).ok_or("telemetry exceeds 64 MiB")?;
                let data = read_at(&mut self.source, sample.offset, sample.size)?;
                match &track.codec {
                    b"djmd" => dji::packet(&data, sample.pts, &mut out.dji)?,
                    b"gpmd" => gpmf(&data, sample, &mut out, 0)?,
                    b"tx3g" | b"text" => subtitle(&data, sample.pts, &mut out)?,
                    b"mebx" => {
                        for (id, value) in boxes(&data)? {
                            let key =
                                keys.as_ref().and_then(|k| k.get(&id)).ok_or("unknown QuickTime key")?;
                            out.field(sample.pts, key.clone(), value)?
                        }
                    }
                    _ => (),
                }
            }
        }
        out.gyro.sort_by(|a, b| a.time.total_cmp(&b.time));
        out.accel.sort_by(|a, b| a.time.total_cmp(&b.time));
        Ok(out)
    }
}
/// Calibration for a rectified pinhole image. The caller supplies a measured
/// constant camera-frame angular velocity in rad/s and signed row readout
/// (positive for top-to-bottom). The reference exposure is the middle row.
pub struct Shutter {
    pub focal: f64,
    pub center: [f64; 2],
    pub readout_s: f64,
    pub omega: [f64; 3],
}
impl Shutter {
    /// Map an observed sensor location to its middle-row image coordinate.
    pub fn rectify(&self, point: [f64; 2], height: usize) -> R<[f64; 2]> {
        let [cx, cy] = self.center;
        let [u, v] = point;
        let [x, y, z] = self.omega;
        let f = self.focal;
        check(
            height > 1 && f > 0. && [cx, cy, u, v, x, y, z, f, self.readout_s].iter().all(|v| v.is_finite()),
            "invalid shutter calibration",
        )?;
        let dt = (v / (height - 1) as f64 - 0.5) * self.readout_s;
        let speed = x.hypot(y).hypot(z);
        if speed == 0. || dt == 0. {
            return Ok(point);
        }
        let (s, c) = (speed * dt).sin_cos();
        let [a, b, d] = [x / speed, y / speed, z / speed];
        let (i, j) = ((u - cx) / f, (v - cy) / f);
        let dot = (a * i + b * j + d) * (1. - c);
        let xx = i * c + s * (b - d * j) + a * dot;
        let yy = j * c + s * (d * i - a) + b * dot;
        let zz = c + s * (a * j - b * i) + d * dot;
        let out = [cx + f * xx / zz, cy + f * yy / zz];
        check(zz > 0. && out.iter().all(|x| x.is_finite()), "shutter projection outside camera")?;
        Ok(out)
    }
}
