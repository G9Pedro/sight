use sight::{
    mesh_io::{decode_ply, parse_ply, PlyError},
    tiles::read_ply_layout,
};

fn header(format: &str, count: usize, extra: &str) -> Vec<u8> {
    format!("ply\nformat {format} 1.0\ncomment end_header in a comment is data\n{extra}element vertex {count}\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n").into_bytes()
}

#[test]
fn readers_reject_overflowing_record_sizes() {
    let path = std::env::temp_dir().join(format!("sight-ply-size-{}.ply", std::process::id()));
    for raw in [
        header("binary_little_endian", usize::MAX, ""),
        header("binary_little_endian", 1, &format!("element padding {}\nproperty double w\n", usize::MAX)),
    ] {
        assert!(matches!(decode_ply(&raw), Err(PlyError::SizeOverflow)));
        std::fs::write(&path, &raw).unwrap();
        assert!(read_ply_layout(&path).unwrap_err().to_string().contains("overflow"));
        // CAD also refuses layouts with another element preceding the vertices.
        assert!(sight::cad::cloud::read_ply(&path).is_err());
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn invalid_faces_never_leave_dangling_indices() {
    for face in ["3 0 1 -1", "3 0 1 3", "3 0 1 1.5", "3 0 1 NaN", "4 0 1 2", "2 0 1", "3.1 0 1 2"] {
        let mut raw = header("ascii", 3, "");
        raw.extend_from_slice(b"0 0 0\n1 0 0\n0 1 0\n");
        raw.extend_from_slice(face.as_bytes());
        assert!(parse_ply(&raw).is_err(), "{face}");
    }
    let mut raw = header("binary_little_endian", 3, "");
    raw.extend([0; 36]);
    raw.push(3);
    for id in [0i32, 1, 3] {
        raw.extend(id.to_le_bytes());
    }
    assert!(
        matches!(parse_ply(&raw),Err(sight::Error::Ply(PlyError::Face(reason))) if reason.contains("out of range"))
    );
}

#[test]
fn real_header_terminator_and_polygon_attributes_survive() {
    let mut raw=String::from_utf8(header("ascii",4,"")).unwrap().replace("element face","property float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face");
    for point in ["0 0", "1 0", "1 1", "0 1"] {
        raw.push_str(&format!("{point} 0 0 0 1 7 11 19\n"));
    }
    raw.push_str("4 0 1 2 3\n");
    let cloud = parse_ply(raw.as_bytes()).unwrap();
    assert_eq!(cloud.faces, [[0, 1, 2], [0, 2, 3]]);
    assert_eq!(cloud.points[2].normal, [0., 0., 1.]);
    assert_eq!(cloud.points[2].rgb, [7, 11, 19]);
    assert!(parse_ply(raw.replace("1 1 0", "NaN 1 0").as_bytes()).is_err());
}

#[test]
fn cad_uses_declared_vertices_only_and_bounds_ascii_counts() {
    let path = std::env::temp_dir().join(format!("sight-cad-ply-{}.ply", std::process::id()));
    let mut raw = header("ascii", 1, "");
    raw.extend_from_slice(b"0 1 2\n");
    std::fs::write(&path, &raw).unwrap();
    let points = sight::cad::cloud::read_ply(&path).unwrap();
    assert_eq!(points.len(), 1);
    assert_eq!(points[0].xyz, [0., 1., 2.]);
    assert_eq!(points[0].rgb, [160; 3]);
    assert!(matches!(decode_ply(&raw), Err(PlyError::Truncated { .. })));
    std::fs::write(&path, header("ascii", usize::MAX, "")).unwrap();
    assert!(sight::cad::cloud::read_ply(&path).is_err());
    std::fs::remove_file(path).unwrap();
}
