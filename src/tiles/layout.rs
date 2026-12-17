//! Resolve vertex offsets once before parallel, seek-based decoding.
use super::*;
use crate::ply::{Header, Scalar};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Field {
    off: usize,
    ty: Scalar,
}

impl Field {
    #[inline]
    pub(super) fn f64(self, rec: &[u8]) -> f64 {
        self.ty.read(&rec[self.off..])
    }
    pub(super) fn color(self, rec: &[u8]) -> u8 {
        let b = &rec[self.off..];
        match self.ty {
            Scalar::U8 | Scalar::I8 => b[0],
            Scalar::U16 | Scalar::I16 => b[1],
            Scalar::F32 | Scalar::F64 => (self.f64(rec) * 255.0).round().clamp(0.0, 255.0) as u8,
            Scalar::I32 | Scalar::U32 => self.f64(rec).clamp(0.0, 255.0) as u8,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlyLayout {
    pub vertices: u64,
    pub data_offset: u64,
    pub stride: usize,
    pub(super) xyz: [Field; 3],
    pub(super) normal: Option<[Field; 3]>,
    pub(super) rgb: Option<[Field; 3]>,
}

impl PlyLayout {
    pub fn has_normals(&self) -> bool {
        self.normal.is_some()
    }
    pub fn has_colors(&self) -> bool {
        self.rgb.is_some()
    }
}

pub fn read_ply_layout(path: &Path) -> crate::error::Result<PlyLayout> {
    let err = |m: String| format!("{}: {m}", path.display());

    let file = File::open(path).map_err(|e| err(e.to_string()))?;
    let header = Header::read(std::io::BufReader::new(&file)).map_err(|e| err(e.to_string()))?;
    if header.format != "binary_little_endian" {
        return Err(crate::Error::InvalidInput(err(format!(
            "PLY format {} is not supported: write it as binary_little_endian",
            header.format
        ))));
    }
    let mut offset = header.body_start;
    for el in &header.elements[..header.vi] {
        offset = el.end_offset(offset).map_err(|e| err(e.into()))?;
    }
    let vertex = &header.elements[header.vi];
    let stride = vertex.stride().ok_or_else(|| err("variable vertex size".into()))?;
    let need = vertex.end_offset(offset).map_err(|e| err(e.into()))? as u64;
    let have = file.metadata().map_err(|e| err(e.to_string()))?.len();
    if have < need {
        return Err(crate::Error::InvalidInput(err(format!(
            "truncated: {} vertices need {need} bytes, the file has {have}",
            vertex.count
        ))));
    }
    let fields = |indices: [usize; 3]| {
        indices.map(|i| {
            let prop = &vertex.props[i];
            Field { off: prop.offset, ty: prop.kind }
        })
    };
    Ok(PlyLayout {
        vertices: vertex.count as u64,
        data_offset: offset as u64,
        stride,
        xyz: fields(header.xyz),
        normal: header.nrm.map(fields),
        rgb: header.rgb.map(fields),
    })
}
