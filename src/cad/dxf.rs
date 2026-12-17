use crate::geom::V3;
use crate::json::IndexMap;

pub struct DxfLine {
    pub layer: String,
    pub closed: bool,
    pub flat: bool,
    pub points: Vec<V3>,
}

pub fn layer_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '$' {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .take(31)
        .collect();
    if s.is_empty() {
        "0".into()
    } else {
        s
    }
}

fn number(x: f64) -> String {
    if !x.is_finite() {
        return "0.0".into();
    }
    let s = format!("{x:.9}");
    let s = s.trim_end_matches('0');
    if s.ends_with('.') {
        format!("{s}0")
    } else {
        s.to_string()
    }
}

pub fn write_dxf(lines: &[DxfLine]) -> String {
    let mut out = String::new();
    let mut pair = |code: u32, value: &str| {
        out.push_str(&format!("{code:>3}\n{value}\n"));
    };
    let lines: Vec<&DxfLine> = lines.iter().filter(|l| l.points.len() >= 2).collect();
    let mut layers: Vec<String> = vec!["0".into()];
    for l in &lines {
        let name = layer_name(&l.layer);
        if !layers.contains(&name) {
            layers.push(name);
        }
    }
    let (mut lo, mut hi) = ([0.; 3], [0.; 3]);
    for (i, p) in lines
        .iter()
        .flat_map(|l| l.points.iter().map(|p| if l.flat { [p[0], p[1], 0.] } else { *p }))
        .enumerate()
    {
        for k in 0..3 {
            lo[k] = if i == 0 { p[k] } else { lo[k].min(p[k]) };
            hi[k] = if i == 0 { p[k] } else { hi[k].max(p[k]) };
        }
    }
    pair(0, "SECTION");
    pair(2, "HEADER");
    pair(9, "$ACADVER");
    pair(1, "AC1009");
    for (name, p) in [("$EXTMIN", lo), ("$EXTMAX", hi)] {
        pair(9, name);
        pair(10, &number(p[0]));
        pair(20, &number(p[1]));
        pair(30, &number(p[2]));
    }
    pair(0, "ENDSEC");
    pair(0, "SECTION");
    pair(2, "TABLES");
    pair(0, "TABLE");
    pair(2, "LTYPE");
    pair(70, "1");
    pair(0, "LTYPE");
    pair(2, "CONTINUOUS");
    pair(70, "0");
    pair(3, "Solid line");
    pair(72, "65");
    pair(73, "0");
    pair(40, "0.0");
    pair(0, "ENDTAB");
    pair(0, "TABLE");
    pair(2, "LAYER");
    pair(70, &layers.len().to_string());
    for (i, name) in layers.iter().enumerate() {
        pair(0, "LAYER");
        pair(2, name);
        pair(70, "0");
        pair(62, &(if i == 0 { 7 } else { 1 + (i - 1) % 6 }).to_string());
        pair(6, "CONTINUOUS");
    }
    pair(0, "ENDTAB");
    pair(0, "ENDSEC");
    pair(0, "SECTION");
    pair(2, "ENTITIES");
    for l in &lines {
        let layer = layer_name(&l.layer);
        pair(0, "POLYLINE");
        pair(8, &layer);
        pair(66, "1");
        pair(10, "0.0");
        pair(20, "0.0");
        pair(30, "0.0");
        pair(70, &((l.closed as u32) | if l.flat { 0 } else { 8 }).to_string());
        for p in &l.points {
            pair(0, "VERTEX");
            pair(8, &layer);
            pair(10, &number(p[0]));
            pair(20, &number(p[1]));
            pair(30, &number(if l.flat { 0. } else { p[2] }));
            pair(70, if l.flat { "0" } else { "32" });
        }
        pair(0, "SEQEND");
        pair(8, &layer);
    }
    pair(0, "ENDSEC");
    pair(0, "EOF");
    out
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DxfCheck {
    pub polylines: usize,
    pub vertices: usize,
    pub closed: usize,
    pub layers: IndexMap<String, usize>,
}

pub fn check_dxf(source: &str) -> crate::error::Result<DxfCheck> {
    let raw: Vec<&str> = source.lines().collect();
    if raw.len() % 2 != 0 {
        return Err("odd number of lines: a group code has no value".into());
    }
    let mut pairs: Vec<(u32, &str)> = Vec::with_capacity(raw.len() / 2);
    for (i, c) in raw.chunks_exact(2).enumerate() {
        let code = c[0]
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("line {}: \"{}\" is not a group code", 2 * i + 1, c[0]))?;
        pairs.push((code, c[1].trim()));
    }
    if pairs.last() != Some(&(0, "EOF")) {
        return Err("file does not end with EOF".into());
    }
    let mut check = DxfCheck::default();
    let mut section: Option<&str> = None;
    let mut seen = vec![];
    let mut declared: Vec<&str> = vec![];
    let mut version = None;
    let mut open: Option<usize> = None;
    let mut entity = "";
    let mut i = 0;
    while i < pairs.len() {
        let (code, value) = pairs[i];
        if code == 0 {
            entity = value;
            match value {
                "SECTION" => {
                    if section.is_some() {
                        return Err("SECTION inside a section".into());
                    }
                    let name = pairs.get(i + 1).filter(|p| p.0 == 2).ok_or("SECTION without a name")?.1;
                    section = Some(name);
                    seen.push(name);
                    i += 1;
                }
                "ENDSEC" => {
                    if section.take().is_none() {
                        return Err("ENDSEC outside a section".into());
                    }
                    if open.is_some() {
                        return Err("POLYLINE without SEQEND".into());
                    }
                }
                "EOF" => {
                    if section.is_some() || i + 1 != pairs.len() {
                        return Err("EOF before the end of the file".into());
                    }
                }
                "POLYLINE" if section == Some("ENTITIES") => {
                    if open.is_some() {
                        return Err("POLYLINE inside a POLYLINE".into());
                    }
                    open = Some(0);
                    check.polylines += 1;
                }
                "VERTEX" if section == Some("ENTITIES") => {
                    *open.as_mut().ok_or("VERTEX outside a POLYLINE")? += 1;
                    check.vertices += 1;
                }
                "SEQEND" if section == Some("ENTITIES") => {
                    let count = open.take().ok_or("SEQEND outside a POLYLINE")?;
                    if count < 2 {
                        return Err(crate::Error::InvalidInput(format!("POLYLINE with {count} vertices")));
                    }
                }
                "LAYER" if section == Some("TABLES") => {
                    declared.push(pairs.get(i + 1).filter(|p| p.0 == 2).ok_or("LAYER without a name")?.1);
                }
                _ if section == Some("ENTITIES") => {
                    return Err(crate::Error::InvalidInput(format!("unexpected entity {value}")))
                }
                _ => {}
            }
        } else if section == Some("HEADER") && code == 9 && value == "$ACADVER" {
            version = pairs.get(i + 1).map(|p| p.1);
        } else if section == Some("ENTITIES") {
            match code {
                8 => {
                    if !declared.contains(&value) {
                        return Err(crate::Error::InvalidInput(format!(
                            "{entity} on undeclared layer \"{value}\""
                        )));
                    }
                    if entity == "POLYLINE" {
                        *check.layers.entry(value.to_string()).or_insert(0) += 1;
                    }
                }
                10 | 20 | 30 => {
                    if !value.parse::<f64>().is_ok_and(|v| v.is_finite()) {
                        return Err(crate::Error::InvalidInput(format!(
                            "{entity} coordinate \"{value}\" is not a finite number"
                        )));
                    }
                }
                70 if entity == "POLYLINE" => {
                    let flags = value.parse::<u32>().map_err(|_| format!("POLYLINE flags \"{value}\""))?;
                    check.closed += (flags & 1) as usize;
                }
                66 | 70 => {
                    value
                        .parse::<u32>()
                        .map_err(|_| format!("{entity} group {code} \"{value}\" is not an integer"))?;
                }
                _ => return Err(crate::Error::InvalidInput(format!("{entity} has unexpected group {code}"))),
            }
        }
        i += 1;
    }
    if version != Some("AC1009") {
        return Err("missing $ACADVER AC1009".into());
    }
    if seen != ["HEADER", "TABLES", "ENTITIES"] {
        return Err(crate::Error::InvalidInput(format!(
            "sections are {seen:?}, expected HEADER, TABLES, ENTITIES"
        )));
    }
    Ok(check)
}
