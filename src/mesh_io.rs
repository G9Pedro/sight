//! Mesh and point cloud files: PLY reader, and hand-written PLY, GLB, STL and OBJ mesh writers.

use crate::auto_types::{write_ply, DenseCloud, DensePoint};
use crate::mesh::Mesh;
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;

#[derive(Clone, Copy, PartialEq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(s: &str) -> Option<Scalar> {
        Some(match s {
            "char" | "int8" => Scalar::I8,
            "uchar" | "uint8" => Scalar::U8,
            "short" | "int16" => Scalar::I16,
            "ushort" | "uint16" => Scalar::U16,
            "int" | "int32" => Scalar::I32,
            "uint" | "uint32" => Scalar::U32,
            "float" | "float32" => Scalar::F32,
            "double" | "float64" => Scalar::F64,
            _ => return None,
        })
    }
    fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }
    fn read(self, b: &[u8]) -> f64 {
        match self {
            Scalar::I8 => b[0] as i8 as f64,
            Scalar::U8 => b[0] as f64,
            Scalar::I16 => i16::from_le_bytes([b[0], b[1]]) as f64,
            Scalar::U16 => u16::from_le_bytes([b[0], b[1]]) as f64,
            Scalar::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            Scalar::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            Scalar::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            Scalar::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        }
    }
    fn is_float(self) -> bool {
        matches!(self, Scalar::F32 | Scalar::F64)
    }
}

struct Property {
    name: String,
    kind: Scalar,
    list: Option<Scalar>,
    offset: usize,
}

struct Element {
    name: String,
    count: usize,
    props: Vec<Property>,
}

impl Element {
    fn stride(&self) -> Option<usize> {
        if self.props.iter().any(|p| p.list.is_some()) {
            return None;
        }
        Some(self.props.iter().map(|p| p.kind.size()).sum())
    }
}

fn color_byte(v: f64, float: bool) -> u8 {
    (if float { v * 255.0 } else { v }).round().clamp(0.0, 255.0) as u8
}

/// Read the vertices (and triangular faces, if any) of a binary little-endian or ASCII PLY.
/// Positions are required; normals and colours are read when present (`nx ny nz`, `red green blue`).
pub fn read_ply(path: &Path) -> Result<DenseCloud, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_ply(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_ply(bytes: &[u8]) -> Result<DenseCloud, String> {
    if !bytes.starts_with(b"ply") {
        return Err("not a PLY file".into());
    }
    let marker = b"end_header";
    let at = bytes.windows(marker.len()).position(|w| w == marker).ok_or("PLY header has no end_header")?;
    let body_start = bytes[at..].iter().position(|&b| b == b'\n').map(|i| at + i + 1).ok_or("PLY header is not terminated")?;
    let header = String::from_utf8_lossy(&bytes[..at]);
    let mut format = String::new();
    let mut elements: Vec<Element> = vec![];
    for line in header.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.first().copied() {
            Some("format") => format = w.get(1).unwrap_or(&"").to_string(),
            Some("element") => {
                let count = w.get(2).and_then(|s| s.parse::<usize>().ok()).ok_or_else(|| format!("bad PLY element line \"{line}\""))?;
                elements.push(Element { name: w.get(1).unwrap_or(&"").to_string(), count, props: vec![] });
            }
            Some("property") => {
                let el = elements.last_mut().ok_or("PLY property before any element")?;
                let offset = el.props.iter().map(|p| p.kind.size()).sum();
                let bad = || format!("unsupported PLY property \"{line}\"");
                if w.get(1) == Some(&"list") {
                    let count = w.get(2).and_then(|s| Scalar::parse(s)).ok_or_else(bad)?;
                    let kind = w.get(3).and_then(|s| Scalar::parse(s)).ok_or_else(bad)?;
                    el.props.push(Property { name: w.get(4).unwrap_or(&"").to_string(), kind, list: Some(count), offset });
                } else {
                    let kind = w.get(1).and_then(|s| Scalar::parse(s)).ok_or_else(bad)?;
                    el.props.push(Property { name: w.get(2).unwrap_or(&"").to_string(), kind, list: None, offset });
                }
            }
            _ => {}
        }
    }
    let vi = elements.iter().position(|e| e.name == "vertex").ok_or("PLY has no vertex element")?;
    let find = |names: &[&str]| elements[vi].props.iter().position(|p| p.list.is_none() && names.contains(&p.name.as_str()));
    let xyz = [find(&["x"]), find(&["y"]), find(&["z"])];
    if xyz.iter().any(Option::is_none) {
        return Err("PLY vertices have no x y z".into());
    }
    let nrm = [find(&["nx", "normal_x"]), find(&["ny", "normal_y"]), find(&["nz", "normal_z"])];
    let rgb = [find(&["red", "r", "diffuse_red"]), find(&["green", "g", "diffuse_green"]), find(&["blue", "b", "diffuse_blue"])];
    let has_normals = nrm.iter().all(Option::is_some);
    let has_colors = rgb.iter().all(Option::is_some);
    let vertex = &elements[vi];
    let make = |get: &dyn Fn(usize) -> f64| {
        let mut p = DensePoint { xyz: [get(xyz[0].unwrap()) as f32, get(xyz[1].unwrap()) as f32, get(xyz[2].unwrap()) as f32], normal: [0.0; 3], rgb: [200; 3], sigma_m: 0.0 };
        if has_normals {
            p.normal = [get(nrm[0].unwrap()) as f32, get(nrm[1].unwrap()) as f32, get(nrm[2].unwrap()) as f32];
        }
        if has_colors {
            p.rgb = std::array::from_fn(|k| color_byte(get(rgb[k].unwrap()), vertex.props[rgb[k].unwrap()].kind.is_float()));
        }
        p
    };
    let mut cloud = DenseCloud { points: vec![], faces: vec![], kind: "ply".into() };
    match format.as_str() {
        "binary_little_endian" => {
            let mut off = body_start;
            for (ei, el) in elements.iter().enumerate() {
                if let Some(stride) = el.stride() {
                    let end = off + stride * el.count;
                    if end > bytes.len() {
                        return Err(format!("PLY is truncated: element {} needs {} bytes, file has {}", el.name, end, bytes.len()));
                    }
                    if ei == vi && stride > 0 {
                        cloud.points = bytes[off..end].par_chunks_exact(stride).map(|rec| make(&|i| vertex.props[i].kind.read(&rec[vertex.props[i].offset..]))).collect();
                    }
                    off = end;
                    continue;
                }
                if ei < vi {
                    return Err(format!("PLY element {} with lists before the vertices is not supported", el.name));
                }
                if el.name != "face" || el.props.len() != 1 {
                    break;
                }
                let (count_kind, index_kind) = (el.props[0].list.unwrap(), el.props[0].kind);
                for _ in 0..el.count {
                    if off + count_kind.size() > bytes.len() {
                        return Err("PLY is truncated in its faces".into());
                    }
                    let n = count_kind.read(&bytes[off..]) as usize;
                    off += count_kind.size();
                    if off + n * index_kind.size() > bytes.len() {
                        return Err("PLY is truncated in its faces".into());
                    }
                    let idx = |k: usize| index_kind.read(&bytes[off + k * index_kind.size()..]) as u32;
                    for k in 2..n {
                        cloud.faces.push([idx(0), idx(k - 1), idx(k)]);
                    }
                    off += n * index_kind.size();
                }
            }
        }
        "ascii" => {
            let text = std::str::from_utf8(&bytes[body_start..]).map_err(|_| "ASCII PLY body is not text")?;
            let mut lines = text.lines().filter(|l| !l.trim().is_empty());
            for (ei, el) in elements.iter().enumerate() {
                for _ in 0..el.count {
                    let line = lines.next().ok_or("PLY is truncated")?;
                    let vals: Vec<f64> = line.split_whitespace().map(|s| s.parse::<f64>().unwrap_or(f64::NAN)).collect();
                    if ei == vi {
                        if vals.len() < el.props.len() {
                            return Err(format!("PLY vertex line \"{line}\" is short"));
                        }
                        cloud.points.push(make(&|i| vals[i]));
                    } else if el.name == "face" && !vals.is_empty() {
                        let n = vals[0] as usize;
                        if vals.len() > n {
                            for k in 2..n {
                                cloud.faces.push([vals[1] as u32, vals[k] as u32, vals[k + 1] as u32]);
                            }
                        }
                    }
                }
            }
        }
        other => return Err(format!("PLY format \"{other}\" is not supported (binary_little_endian or ascii)")),
    }
    Ok(cloud)
}

fn create(path: &Path) -> Result<std::io::BufWriter<std::fs::File>, String> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
    }
    std::fs::File::create(path).map(|f| std::io::BufWriter::with_capacity(1 << 20, f)).map_err(|e| format!("{}: {e}", path.display()))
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

/// Binary glTF 2.0: one mesh primitive with POSITION, NORMAL, COLOR_0 and 32-bit indices.
/// COLOR_0 is linear RGBA as the specification requires (normalized unsigned short, so the
/// sRGB source colours survive the conversion); coordinates are written as they are in the cloud.
pub fn glb_bytes(mesh: &Mesh) -> Result<Vec<u8>, String> {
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
    let json = serde_json::json!({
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
    let mut json = serde_json::to_vec(&json).map_err(|e| e.to_string())?;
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

pub fn write_glb(path: &Path, mesh: &Mesh) -> Result<(), String> {
    let bytes = glb_bytes(mesh)?;
    let mut f = create(path)?;
    f.write_all(&bytes).and_then(|_| f.flush()).map_err(|e| format!("{}: {e}", path.display()))
}

/// Binary STL: per-facet normal and three vertices; STL carries no colour.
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
        for k in 0..3 {
            let v = if l > 0.0 { (n[k] / l) as f32 } else { 0.0 };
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

pub fn write_stl(path: &Path, mesh: &Mesh) -> Result<(), String> {
    let mut f = create(path)?;
    f.write_all(&stl_bytes(mesh)).and_then(|_| f.flush()).map_err(|e| format!("{}: {e}", path.display()))
}

/// Wavefront OBJ with per-vertex normals and the common `v x y z r g b` colour extension.
pub fn write_obj(path: &Path, mesh: &Mesh) -> Result<(), String> {
    let mut f = create(path)?;
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    writeln!(f, "# sight {} surface mesh: {} vertices, {} triangles", env!("CARGO_PKG_VERSION"), mesh.positions.len(), mesh.triangles.len()).map_err(io)?;
    for (i, p) in mesh.positions.iter().enumerate() {
        let c = mesh.colors.get(i).copied().unwrap_or([200; 3]);
        writeln!(f, "v {} {} {} {:.4} {:.4} {:.4}", p[0], p[1], p[2], c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0).map_err(io)?;
    }
    for i in 0..mesh.positions.len() {
        let n = normal_of(mesh, i);
        writeln!(f, "vn {:.5} {:.5} {:.5}", n[0], n[1], n[2]).map_err(io)?;
    }
    for t in &mesh.triangles {
        writeln!(f, "f {0}//{0} {1}//{1} {2}//{2}", t[0] + 1, t[1] + 1, t[2] + 1).map_err(io)?;
    }
    f.flush().map_err(io)
}

/// Binary PLY mesh in the same vertex layout as `dense.ply`, with a face element.
pub fn write_ply_mesh(path: &Path, mesh: &Mesh) -> Result<(), String> {
    let points: Vec<DensePoint> = (0..mesh.positions.len()).map(|i| DensePoint { xyz: mesh.positions[i], normal: normal_of(mesh, i), rgb: mesh.colors.get(i).copied().unwrap_or([200; 3]), sigma_m: 0.0 }).collect();
    write_ply(path, &points, &mesh.triangles)
}

pub fn format_of(path: &Path) -> Result<&'static str, String> {
    match path.extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("glb") => Ok("glb"),
        Some("ply") => Ok("ply"),
        Some("stl") => Ok("stl"),
        Some("obj") => Ok("obj"),
        _ => Err(format!("{}: mesh output must end in .glb, .ply, .stl or .obj", path.display())),
    }
}

/// Write `mesh` in the format its extension names; returns that format.
pub fn write_mesh(path: &Path, mesh: &Mesh) -> Result<&'static str, String> {
    let format = format_of(path)?;
    match format {
        "glb" => write_glb(path, mesh)?,
        "ply" => write_ply_mesh(path, mesh)?,
        "stl" => write_stl(path, mesh)?,
        _ => write_obj(path, mesh)?,
    }
    Ok(format)
}
