//! Read a tileset manifest and decode quantized node payloads.

use super::*;

#[derive(Clone, Debug, PartialEq)]
pub struct TileNode {
    pub level: u32,
    pub cell: [u32; 3],
    pub points: u64,
    pub file: usize,
    pub offset: u64,
    pub byte_length: u64,
    pub spacing: f64,
    pub child_mask: u8,
    pub first_child: usize,
    pub parent: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tileset {
    pub dir: PathBuf,
    pub json: Value,
    pub cube: Cube,
    pub points: u64,
    pub bytes_per_point: u64,
    pub has_normals: bool,
    pub files: Vec<(String, u64)>,
    pub nodes: Vec<TileNode>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodedNode {
    pub xyz: Vec<[f32; 3]>,
    pub rgb: Vec<[u8; 3]>,
    pub normal: Vec<[f32; 3]>,
}

pub fn read_tileset(dir: &Path) -> crate::error::Result<Tileset> {
    let path = dir.join(TILESET_FILE);
    let json: Value = crate::json::from_str(&std::fs::read_to_string(&path).map_err(io_err(&path))?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if json["format"] != FORMAT_NAME || json["version"] != FORMAT_VERSION {
        return Err(crate::Error::Format(format!(
            "{}: not a {FORMAT_NAME} version {FORMAT_VERSION} tile set",
            path.display()
        )));
    }
    let bad = |what: &str| format!("{}: missing or invalid {what}", path.display());
    let f3 = |v: &Value| -> Option<[f64; 3]> {
        Some([v.get(0)?.as_f64()?, v.get(1)?.as_f64()?, v.get(2)?.as_f64()?])
    };
    let cube = Cube {
        min: f3(&json["cube"]["min"]).ok_or_else(|| bad("cube.min"))?,
        size: json["cube"]["size"].as_f64().ok_or_else(|| bad("cube.size"))?,
    };
    let bytes_per_point =
        json["encoding"]["bytesPerPoint"].as_u64().ok_or_else(|| bad("encoding.bytesPerPoint"))?;
    let has_normals = json["encoding"]["normal"] == "oct16";
    let files: Vec<(String, u64)> = json["files"]
        .as_array()
        .ok_or_else(|| bad("files"))?
        .iter()
        .filter_map(|f| Some((f["name"].as_str()?.to_string(), f["bytes"].as_u64()?)))
        .collect();
    let column = |k: &str| -> crate::error::Result<Vec<u64>> {
        json["nodes"][k]
            .as_array()
            .ok_or_else(|| bad(k))?
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| crate::Error::Format(bad(k))))
            .collect()
    };
    let (mask, points, file, offset) =
        (column("childMask")?, column("points")?, column("file")?, column("offset")?);
    let spacing: Vec<f64> = json["nodes"]["spacing"]
        .as_array()
        .ok_or_else(|| bad("spacing"))?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let n = mask.len();
    if spacing.len() != n
        || points.len() != n
        || file.len() != n
        || offset.len() != n
        || json["nodes"]["count"].as_u64() != Some(n as u64)
        || n == 0
    {
        return Err(crate::Error::Format(bad("nodes")));
    }
    let mut nodes: Vec<TileNode> = (0..n)
        .map(|i| TileNode {
            level: 0,
            cell: [0; 3],
            points: points[i],
            file: file[i] as usize,
            offset: offset[i],
            byte_length: points[i] * bytes_per_point,
            spacing: spacing[i],
            child_mask: mask[i] as u8,
            first_child: 0,
            parent: None,
        })
        .collect();
    let mut next = 1;
    for i in 0..n {
        nodes[i].first_child = next;
        let (level, cell) = (nodes[i].level, nodes[i].cell);
        for c in 0..8 {
            if nodes[i].child_mask & (1 << c) != 0 {
                let k = nodes.get_mut(next).ok_or_else(|| bad("nodes.childMask"))?;
                k.level = level + 1;
                k.cell = child_cell(cell, c);
                k.parent = Some(i);
                next += 1;
            }
        }
    }
    if next != n {
        return Err(crate::Error::Format(bad("nodes.childMask")));
    }
    Ok(Tileset {
        dir: dir.to_path_buf(),
        cube,
        points: json["points"].as_u64().ok_or_else(|| bad("points"))?,
        bytes_per_point,
        has_normals,
        files,
        nodes,
        json,
    })
}

pub fn decode_node(ts: &Tileset, index: usize) -> crate::error::Result<DecodedNode> {
    let node = &ts.nodes[index];
    let path = ts.dir.join(&ts.files[node.file].0);
    let file = File::open(&path).map_err(io_err(&path))?;
    let mut buf = vec![0u8; node.byte_length as usize];
    read_at(&file, &mut buf, node.offset).map_err(io_err(&path))?;
    let n = node.points as usize;
    let c = ts.cube.node(node.level, node.cell);
    let mut out = DecodedNode::default();
    for i in 0..n {
        let q = |a: usize| u16::from_le_bytes([buf[i * 6 + a * 2], buf[i * 6 + a * 2 + 1]]) as f64;
        out.xyz.push([0, 1, 2].map(|a| (c.min[a] + q(a) / 65535.0 * c.size) as f32));
        out.rgb.push([buf[n * 6 + i * 3], buf[n * 6 + i * 3 + 1], buf[n * 6 + i * 3 + 2]]);
        if ts.has_normals {
            out.normal.push(decode_normal([buf[n * 9 + i * 2], buf[n * 9 + i * 2 + 1]]));
        }
    }
    Ok(out)
}
