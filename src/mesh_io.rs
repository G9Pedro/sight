use crate::auto_types::{write_ply, DenseCloud, DensePoint};
use crate::mesh::Mesh;
use crate::scheduler::prelude::*;
use std::io::Write;
use std::path::Path;

use crate::ply::Header;

fn color_byte(v: f64, float: bool) -> u8 {
    (if float { v * 255.0 } else { v }).round().clamp(0.0, 255.0) as u8
}

pub fn read_ply(path: &Path) -> crate::error::Result<DenseCloud> {
    let bytes = std::fs::read(path).map_err(|e| crate::Error::io(path, e))?;
    Ok(parse_ply(&bytes).map_err(|e| format!("{}: {e}", path.display()))?)
}

#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlyError {
    Header(String),
    Unsupported(String),
    SizeOverflow,
    Truncated { element: String },
    Face(&'static str),
    InvalidData(&'static str),
}

impl std::fmt::Display for PlyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Header(message) => f.write_str(message),
            Self::Unsupported(name) => write!(f, "unsupported PLY format or element: {name}"),
            Self::SizeOverflow => f.write_str("PLY element byte count overflow"),
            Self::Truncated { element } => write!(f, "PLY is truncated in element {element}"),
            Self::Face(message) | Self::InvalidData(message) => f.write_str(message),
        }
    }
}
impl std::error::Error for PlyError {}

/// Fan triangulation is shared by ASCII and binary PLY. Validate every
/// reference before any downstream operation can index the point array.
fn append_polygon(
    faces: &mut Vec<[u32; 3]>,
    vertices: usize,
    count: usize,
    read: impl Fn(usize) -> f64,
) -> Result<(), PlyError> {
    if count < 3 {
        return Err(PlyError::Face("PLY face requires at least three vertices"));
    }
    let index = |k| {
        let value = read(k);
        let id = value as u32;
        if id as f64 != value || id as usize >= vertices {
            return Err(PlyError::Face("PLY face vertex index out of range"));
        }
        Ok(id)
    };
    let first = index(0)?;
    let mut previous = index(1)?;
    for k in 2..count {
        let next = index(k)?;
        faces.push([first, previous, next]);
        previous = next;
    }
    Ok(())
}

pub fn parse_ply(bytes: &[u8]) -> crate::error::Result<DenseCloud> {
    decode_ply(bytes).map_err(crate::Error::Ply)
}

/// Decode with structured errors for callers that need to decide whether to retry.
pub fn decode_ply(bytes: &[u8]) -> Result<DenseCloud, PlyError> {
    decode(bytes, Contents::Mesh)
}

enum Contents {
    Mesh,
    CadPoints,
}

/// CAD fits the vertices alone. A mesh can carry face attributes that the
/// triangle importer does not understand and that the fit does not need.
pub(crate) fn cad_points(bytes: &[u8]) -> Result<Vec<DensePoint>, PlyError> {
    decode(bytes, Contents::CadPoints).map(|cloud| cloud.points)
}

fn decode(bytes: &[u8], contents: Contents) -> Result<DenseCloud, PlyError> {
    let Header { format, body_start, mut elements, vi, xyz, nrm, rgb } =
        Header::read(bytes).map_err(|e| PlyError::Header(e.to_string()))?;
    let default_gray = match contents {
        Contents::Mesh => 200,
        Contents::CadPoints => {
            if vi != 0 {
                return Err(PlyError::Unsupported("expected vertices first".into()));
            }
            elements.truncate(1);
            160
        }
    };
    let vertex = &elements[vi];
    for face in elements.iter().filter(|el| el.name == "face" && el.count > 0) {
        match face.props.as_slice() {
            [indices]
                if indices.list.is_some()
                    && !indices.kind.is_float()
                    && matches!(indices.name.as_str(), "vertex_indices" | "vertex_index") => {}
            _ => return Err(PlyError::Face("expected a single integer vertex_indices list per PLY face")),
        }
    }
    let make = |get: &dyn Fn(usize) -> f64| DensePoint {
        xyz: xyz.map(|i| get(i) as f32),
        normal: nrm.map_or([0.; 3], |fields| fields.map(|i| get(i) as f32)),
        rgb: rgb.map_or([default_gray; 3], |fields| {
            fields.map(|i| color_byte(get(i), vertex.props[i].kind.is_float()))
        }),
        sigma_m: 0.,
    };
    let mut cloud = DenseCloud { points: vec![], faces: vec![], kind: "ply".into() };
    match format.as_str() {
        "binary_little_endian" => {
            let mut off = body_start;
            for (ei, el) in elements.iter().enumerate() {
                if let Some(stride) = el.stride() {
                    let end = el.end_offset(off).map_err(|_| PlyError::SizeOverflow)?;
                    if end > bytes.len() {
                        return Err(PlyError::Truncated { element: el.name.clone() });
                    }
                    if ei == vi && stride > 0 {
                        cloud.points = bytes[off..end]
                            .par_chunks_exact(stride)
                            .map(|rec| make(&|i| vertex.props[i].kind.read(&rec[vertex.props[i].offset..])))
                            .collect();
                    }
                    off = end;
                    continue;
                }
                if el.name != "face" {
                    if el.count == 0 {
                        continue;
                    }
                    if ei > vi && elements[ei + 1..].iter().all(|next| next.name != "face") {
                        break;
                    }
                    return Err(PlyError::Unsupported(format!("list element {}", el.name)));
                }
                if el.count == 0 {
                    continue;
                }
                let count_kind = el.props[0].list.ok_or(PlyError::Face("missing face list type"))?;
                let index_kind = el.props[0].kind;
                for _ in 0..el.count {
                    if off + count_kind.size() > bytes.len() {
                        return Err(PlyError::Truncated { element: el.name.clone() });
                    }
                    let n = count_kind.read(&bytes[off..]) as usize;
                    off += count_kind.size();
                    if n > (bytes.len() - off) / index_kind.size() {
                        return Err(PlyError::Truncated { element: el.name.clone() });
                    }
                    append_polygon(&mut cloud.faces, vertex.count, n, |k| {
                        index_kind.read(&bytes[off + k * index_kind.size()..])
                    })?;
                    off += n * index_kind.size();
                }
            }
        }
        "ascii" => {
            let text = std::str::from_utf8(&bytes[body_start..])
                .map_err(|_| PlyError::InvalidData("ASCII PLY body is not text"))?;
            let mut lines = text.lines().filter(|l| !l.trim().is_empty());
            for (ei, el) in elements.iter().enumerate() {
                for _ in 0..el.count {
                    let line =
                        lines.next().ok_or_else(|| PlyError::Truncated { element: el.name.clone() })?;
                    let vals: Vec<f64> =
                        line.split_whitespace().map(|s| s.parse::<f64>().unwrap_or(f64::NAN)).collect();
                    if ei == vi {
                        if vals.len() < el.props.len() {
                            return Err(PlyError::Truncated { element: el.name.clone() });
                        }
                        cloud.points.push(make(&|i| vals[i]));
                    } else if el.name == "face" && !vals.is_empty() {
                        let n = vals[0] as usize;
                        if vals[0] != n as f64 || n >= vals.len() {
                            return Err(PlyError::Face("invalid or truncated PLY face"));
                        }
                        append_polygon(&mut cloud.faces, vertex.count, n, |k| vals[k + 1])?;
                    }
                }
            }
        }
        other => return Err(PlyError::Unsupported(other.to_owned())),
    }
    if cloud.points.iter().any(|p| !p.xyz.iter().all(|v| v.is_finite())) {
        return Err(PlyError::InvalidData("non-finite PLY vertex coordinate"));
    }
    Ok(cloud)
}

fn create(path: &Path) -> crate::error::Result<std::io::BufWriter<std::fs::File>> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| crate::Error::io(dir, e))?;
        }
    }
    Ok(std::fs::File::create(path)
        .map(|f| std::io::BufWriter::with_capacity(1 << 20, f))
        .map_err(|e| format!("{}: {e}", path.display()))?)
}

fn normal_of(mesh: &Mesh, i: usize) -> [f32; 3] {
    let n = mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if l > 1e-6 && l.is_finite() {
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn srgb_to_linear_u16(c: u8) -> u16 {
    let s = c as f64 / 255.0;
    let l = if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) };
    (l * 65535.0).round() as u16
}

pub fn glb_bytes(mesh: &Mesh) -> crate::error::Result<Vec<u8>> {
    let nv = mesh.positions.len();
    let ni = mesh.triangles.len() * 3;
    if nv == 0 || ni == 0 {
        return Err("mesh is empty".into());
    }
    let (pos_len, nrm_len, col_len, idx_len) = (nv * 12, nv * 12, nv * 8, ni * 4);
    let bin_len = pos_len + nrm_len + col_len + idx_len;
    if bin_len as u64 > u32::MAX as u64 - (1 << 20) {
        return Err("mesh is too large for one GLB buffer; decimate it with --target-tris".into());
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let json = crate::json::json!({
        "asset": { "version": "2.0", "generator": format!("sight {}", env!("CARGO_PKG_VERSION")) },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": "surface" }],
        "materials": [{ "name": "vertex colour", "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0 }, "doubleSided": true }],
        "meshes": [{ "name": "surface", "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1, "COLOR_0": 2 }, "indices": 3, "material": 0, "mode": 4 }] }],
        "buffers": [{ "byteLength": bin_len }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": pos_len, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_len, "byteLength": nrm_len, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_len + nrm_len, "byteLength": col_len, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_len + nrm_len + col_len, "byteLength": idx_len, "target": 34963 },
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3", "min": lo, "max": hi },
            { "bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5123, "normalized": true, "count": nv, "type": "VEC4" },
            { "bufferView": 3, "componentType": 5125, "count": ni, "type": "SCALAR" },
        ],
    });
    let mut json = crate::json::to_vec(&json)?;
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + bin_len;
    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin_len as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    for p in &mesh.positions {
        for v in p {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for i in 0..nv {
        for v in normal_of(mesh, i) {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    let lut: Vec<u16> = (0..=255u8).map(srgb_to_linear_u16).collect();
    for i in 0..nv {
        let c = mesh.colors.get(i).copied().unwrap_or([200; 3]);
        for k in 0..3 {
            out.extend_from_slice(&lut[c[k] as usize].to_le_bytes());
        }
        out.extend_from_slice(&u16::MAX.to_le_bytes());
    }
    for t in &mesh.triangles {
        for v in t {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

pub fn write_glb(path: &Path, mesh: &Mesh) -> crate::error::Result<()> {
    let bytes = glb_bytes(mesh)?;
    let mut f = create(path)?;
    Ok(f.write_all(&bytes).and_then(|_| f.flush()).map_err(|e| format!("{}: {e}", path.display()))?)
}

pub fn stl_bytes(mesh: &Mesh) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(84 + mesh.triangles.len() * 50);
    let mut header = [b' '; 80];
    let title = format!("sight {} surface mesh", env!("CARGO_PKG_VERSION"));
    header[..title.len()].copy_from_slice(title.as_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&(mesh.triangles.len() as u32).to_le_bytes());
    for t in &mesh.triangles {
        let p: [[f32; 3]; 3] = std::array::from_fn(|k| mesh.positions[t[k] as usize]);
        let e1: [f64; 3] = std::array::from_fn(|k| (p[1][k] - p[0][k]) as f64);
        let e2: [f64; 3] = std::array::from_fn(|k| (p[2][k] - p[0][k]) as f64);
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        for &component in &n {
            let v = if l > 0.0 { (component / l) as f32 } else { 0.0 };
            out.extend_from_slice(&v.to_le_bytes());
        }
        for q in p {
            for v in q {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&[0, 0]);
    }
    out
}

pub fn write_stl(path: &Path, mesh: &Mesh) -> crate::error::Result<()> {
    let mut f = create(path)?;
    Ok(f.write_all(&stl_bytes(mesh))
        .and_then(|_| f.flush())
        .map_err(|e| format!("{}: {e}", path.display()))?)
}

pub fn write_obj(path: &Path, mesh: &Mesh) -> crate::error::Result<()> {
    let mut f = create(path)?;
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    writeln!(
        f,
        "# sight {} surface mesh: {} vertices, {} triangles",
        env!("CARGO_PKG_VERSION"),
        mesh.positions.len(),
        mesh.triangles.len()
    )
    .map_err(io)?;
    for (i, p) in mesh.positions.iter().enumerate() {
        let c = mesh.colors.get(i).copied().unwrap_or([200; 3]);
        writeln!(
            f,
            "v {} {} {} {:.4} {:.4} {:.4}",
            p[0],
            p[1],
            p[2],
            c[0] as f32 / 255.0,
            c[1] as f32 / 255.0,
            c[2] as f32 / 255.0
        )
        .map_err(io)?;
    }
    for i in 0..mesh.positions.len() {
        let n = normal_of(mesh, i);
        writeln!(f, "vn {:.5} {:.5} {:.5}", n[0], n[1], n[2]).map_err(io)?;
    }
    for t in &mesh.triangles {
        writeln!(f, "f {0}//{0} {1}//{1} {2}//{2}", t[0] + 1, t[1] + 1, t[2] + 1).map_err(io)?;
    }
    Ok(f.flush().map_err(io)?)
}

pub fn write_ply_mesh(path: &Path, mesh: &Mesh) -> crate::error::Result<()> {
    let points: Vec<DensePoint> = (0..mesh.positions.len())
        .map(|i| DensePoint {
            xyz: mesh.positions[i],
            normal: normal_of(mesh, i),
            rgb: mesh.colors.get(i).copied().unwrap_or([200; 3]),
            sigma_m: 0.0,
        })
        .collect();
    write_ply(path, &points, &mesh.triangles)
}

pub fn format_of(path: &Path) -> crate::error::Result<&'static str> {
    match path.extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("glb") => Ok("glb"),
        Some("ply") => Ok("ply"),
        Some("stl") => Ok("stl"),
        Some("obj") => Ok("obj"),
        _ => Err(crate::Error::InvalidInput(format!(
            "{}: mesh output must end in .glb, .ply, .stl or .obj",
            path.display()
        ))),
    }
}

pub fn write_mesh(path: &Path, mesh: &Mesh) -> crate::error::Result<&'static str> {
    let format = format_of(path)?;
    match format {
        "glb" => write_glb(path, mesh)?,
        "ply" => write_ply_mesh(path, mesh)?,
        "stl" => write_stl(path, mesh)?,
        _ => write_obj(path, mesh)?,
    }
    Ok(format)
}
