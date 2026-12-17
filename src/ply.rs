//! Shared wire layout for the in-memory mesh decoder and streaming tile reader.
use std::io::BufRead;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Scalar {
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
    pub(crate) fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }
    pub(crate) fn read(self, b: &[u8]) -> f64 {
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
    pub(crate) fn is_float(self) -> bool {
        matches!(self, Scalar::F32 | Scalar::F64)
    }
}

pub(crate) struct Property {
    pub(crate) name: String,
    pub(crate) kind: Scalar,
    pub(crate) list: Option<Scalar>,
    pub(crate) offset: usize,
}

pub(crate) struct Element {
    pub(crate) name: String,
    pub(crate) count: usize,
    pub(crate) props: Vec<Property>,
}

impl Element {
    pub(crate) fn stride(&self) -> Option<usize> {
        if self.props.iter().any(|p| p.list.is_some()) {
            return None;
        }
        Some(self.props.iter().map(|p| p.kind.size()).sum())
    }
}

pub(crate) struct Header {
    pub format: String,
    pub body_start: usize,
    pub elements: Vec<Element>,
    pub vi: usize,
    pub xyz: [usize; 3],
    pub nrm: Option<[usize; 3]>,
    pub rgb: Option<[usize; 3]>,
}

impl Element {
    pub(crate) fn end_offset(&self, start: usize) -> Result<usize, &'static str> {
        self.stride()
            .ok_or("PLY list element has variable length")?
            .checked_mul(self.count)
            .and_then(|len| start.checked_add(len))
            .ok_or("PLY element byte count overflow")
    }
}

impl Header {
    pub(crate) fn read(reader: impl BufRead) -> crate::error::Result<Self> {
        // Bound the scan even if the file never supplies a newline.
        let mut reader = reader.take(1 << 20);
        let mut line = String::new();
        let mut body_start = 0;
        let mut format = String::new();
        let mut elements: Vec<Element> = Vec::new();
        let mut offset = 0;
        loop {
            line.clear();
            let len = reader.read_line(&mut line).map_err(|e| format!("invalid PLY header: {e}"))?;
            if !line.ends_with('\n') {
                return Err("missing end_header within 1 MiB".into());
            }
            if body_start == 0 && line.trim() != "ply" {
                return Err("not a PLY file".into());
            }
            body_start += len;
            let mut words = line.split_whitespace();
            match words.next() {
                Some("end_header") if words.next().is_none() => break,
                Some("format") => format = words.next().ok_or("missing PLY format")?.to_owned(),
                Some("element") => {
                    let name = words.next().ok_or("missing PLY element name")?.to_owned();
                    let count =
                        words.next().and_then(|s| s.parse().ok()).ok_or("invalid PLY element count")?;
                    elements.push(Element { name, count, props: vec![] });
                    offset = 0;
                }
                Some("property") => {
                    let el = elements.last_mut().ok_or("PLY property before any element")?;
                    let mut ty = words.next();
                    let list = if ty == Some("list") {
                        let count =
                            words.next().and_then(Scalar::parse).ok_or("invalid PLY list count type")?;
                        if count.is_float() {
                            return Err("PLY list count must be integral".into());
                        }
                        ty = words.next();
                        Some(count)
                    } else {
                        None
                    };
                    let kind = ty.and_then(Scalar::parse).ok_or("unsupported PLY property type")?;
                    let name = words.next().ok_or("missing PLY property name")?.to_owned();
                    el.props.push(Property { name, kind, list, offset });
                    offset += kind.size();
                }
                _ => {}
            }
        }
        if format.is_empty() {
            return Err("PLY header has no format line".into());
        }
        let vi = elements.iter().position(|e| e.name == "vertex").ok_or("PLY has no vertex element")?;
        let find = |names: &[&str]| {
            elements[vi].props.iter().position(|p| p.list.is_none() && names.contains(&p.name.as_str()))
        };
        let channels = |names: [&[&str]; 3]| -> Option<[usize; 3]> {
            let [x, y, z] = names.map(find);
            Some([x?, y?, z?])
        };
        let xyz = channels([&["x"], &["y"], &["z"]]).ok_or("PLY vertices have no x y z")?;
        let nrm = channels([&["nx", "normal_x"], &["ny", "normal_y"], &["nz", "normal_z"]]);
        let rgb = channels([
            &["red", "r", "diffuse_red"],
            &["green", "g", "diffuse_green"],
            &["blue", "b", "diffuse_blue"],
        ]);
        let vertex = &elements[vi];
        if vertex.stride().is_none() {
            return Err("PLY vertex list properties are unsupported".into());
        }

        Ok(Self { format, body_start, elements, vi, xyz, nrm, rgb })
    }
}
