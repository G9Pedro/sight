// Packs HEVC streams for the Blood tests: "HVCB", the hvcC record, then each access unit with
// four byte NAL lengths, every part behind a big-endian u32 size.
//   hevc_pack IN OUT       IN is an Annex B stream, or an .mp4 read by the Rust container
use sight::video::Movie;

fn part(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(data);
}

fn nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let mut e = if k + 1 < starts.len() { starts[k + 1] - 3 } else { data.len() };
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        if e - s >= 2 {
            out.push(&data[s..e]);
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let mut out = b"HVCB".to_vec();
    if args[1].ends_with(".mp4") {
        let mut movie = Movie::from_bytes(&data[..]).unwrap();
        part(&mut out, &movie.video.config.clone());
        // `samples` is in presentation order; the parts go in decode order.
        let samples = movie.video.samples.clone();
        for j in 0..samples.len() {
            let k = movie.presentation.iter().position(|&p| p == j).unwrap();
            part(&mut out, &movie.sample_data(&samples[k]).unwrap());
        }
    } else {
        let all = nals(&data);
        // The record holds the parameter sets that precede the first picture.
        let mut config = vec![0u8; 23];
        config[0] = 1;
        config[21] = 3;
        let first_vcl = all.iter().position(|n| (n[0] >> 1) & 0x3f < 32).unwrap_or(all.len());
        let mut arrays = 0;
        for kind in [32u8, 33, 34] {
            let sets: Vec<_> = all[..first_vcl].iter().filter(|n| (n[0] >> 1) & 0x3f == kind).collect();
            if sets.is_empty() {
                continue;
            }
            arrays += 1;
            config.push(kind);
            config.extend_from_slice(&(sets.len() as u16).to_be_bytes());
            for n in sets {
                config.extend_from_slice(&(n.len() as u16).to_be_bytes());
                config.extend_from_slice(n);
            }
        }
        config[22] = arrays;
        part(&mut out, &config);
        let mut unit: Vec<u8> = Vec::new();
        let mut has_picture = false;
        for n in &all[first_vcl..] {
            let kind = (n[0] >> 1) & 0x3f;
            let starts_unit = if kind < 32 {
                n.len() > 2 && n[2] & 0x80 != 0
            } else {
                matches!(kind, 32..=35 | 39 | 41..=44 | 48..=55)
            };
            if has_picture && starts_unit {
                part(&mut out, &unit);
                unit.clear();
                has_picture = false;
            }
            unit.extend_from_slice(&(n.len() as u32).to_be_bytes());
            unit.extend_from_slice(n);
            has_picture |= kind < 32;
        }
        if !unit.is_empty() {
            part(&mut out, &unit);
        }
    }
    std::fs::write(&args[2], out).unwrap();
}
