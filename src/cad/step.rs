use super::fit::frame;
use super::{BoxPrim, CadModel, CylinderPrim, PlanePrim, Primitive, SpherePrim};
use crate::geom::{add, cross, dot, norm, sub, unit, V2, V3};
use crate::json::IndexMap;
use std::collections::HashMap;

fn real(x: f64) -> String {
    if x == 0. || !x.is_finite() {
        return "0.".into();
    }
    let s = format!("{x:.9}");
    let s = s.trim_end_matches('0');
    if s == "-0." {
        "0.".into()
    } else {
        s.to_string()
    }
}

fn text(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control() && *c != '\\')
        .collect::<String>()
        .replace('\'', "''")
}

fn refs(ids: &[usize]) -> String {
    ids.iter().map(|i| format!("#{i}")).collect::<Vec<_>>().join(",")
}

struct Writer {
    lines: Vec<String>,
}

impl Writer {
    fn add(&mut self, body: String) -> usize {
        self.lines.push(body);
        self.lines.len()
    }
    fn point(&mut self, p: &V3) -> usize {
        self.add(format!("CARTESIAN_POINT('',({},{},{}))", real(p[0]), real(p[1]), real(p[2])))
    }
    fn dir(&mut self, d: &V3) -> usize {
        let d = unit(d);
        self.add(format!("DIRECTION('',({},{},{}))", real(d[0]), real(d[1]), real(d[2])))
    }
    fn placement(&mut self, origin: &V3, z: &V3, x: &V3) -> usize {
        let x = unit(&add(x, z, -dot(x, z) / dot(z, z)));
        let (o, zd, xd) = (self.point(origin), self.dir(z), self.dir(&x));
        self.add(format!("AXIS2_PLACEMENT_3D('',#{o},#{zd},#{xd})"))
    }
    fn vertex(&mut self, p: &V3) -> usize {
        let c = self.point(p);
        self.add(format!("VERTEX_POINT('',#{c})"))
    }
    fn line_edge(&mut self, va: usize, vb: usize, a: &V3, b: &V3) -> usize {
        let d = sub(b, a);
        let (p, dir) = (self.point(a), self.dir(&d));
        let v = self.add(format!("VECTOR('',#{dir},{})", real(norm(&d))));
        let line = self.add(format!("LINE('',#{p},#{v})"));
        self.add(format!("EDGE_CURVE('',#{va},#{vb},#{line},.T.)"))
    }
    fn circle_edge(&mut self, v: usize, centre: &V3, axis: &V3, x: &V3, r: f64) -> usize {
        let ax = self.placement(centre, axis, x);
        let circle = self.add(format!("CIRCLE('',#{ax},{})", real(r)));
        self.add(format!("EDGE_CURVE('',#{v},#{v},#{circle},.T.)"))
    }
    fn oriented(&mut self, edge: usize, forward: bool) -> usize {
        self.add(format!("ORIENTED_EDGE('',*,*,#{edge},{})", if forward { ".T." } else { ".F." }))
    }
    fn bound(&mut self, oriented: &[usize], outer: bool) -> usize {
        let l = self.add(format!("EDGE_LOOP('',({}))", refs(oriented)));
        self.add(format!("{}('',#{l},.T.)", if outer { "FACE_OUTER_BOUND" } else { "FACE_BOUND" }))
    }
    fn plane_face(&mut self, origin: &V3, normal: &V3, x: &V3, bounds: &[usize]) -> usize {
        let ax = self.placement(origin, normal, x);
        let plane = self.add(format!("PLANE('',#{ax})"));
        self.add(format!("ADVANCED_FACE('',({}),#{plane},.T.)", refs(bounds)))
    }
    fn polygon_bound(&mut self, ring: &[V3], outer: bool) -> usize {
        let verts: Vec<usize> = ring.iter().map(|p| self.vertex(p)).collect();
        let n = ring.len();
        let edges: Vec<usize> = (0..n)
            .map(|i| {
                let e = self.line_edge(verts[i], verts[(i + 1) % n], &ring[i], &ring[(i + 1) % n]);
                self.oriented(e, true)
            })
            .collect();
        self.bound(&edges, outer)
    }
}

fn clean_ring(ring: &[V3], min_edge: f64) -> Vec<V3> {
    let mut out: Vec<V3> = vec![];
    for p in ring {
        if out.last().is_none_or(|q| norm(&sub(p, q)) > min_edge) {
            out.push(*p);
        }
    }
    while out.len() > 1 && norm(&sub(&out[0], &out[out.len() - 1])) <= min_edge {
        out.pop();
    }
    out
}

fn plane_shell(w: &mut Writer, p: &PlanePrim) -> Option<usize> {
    let lift = |ring: &[V2]| -> Vec<V3> {
        clean_ring(
            &ring.iter().map(|q| add(&add(&p.point, &p.u, q[0]), &p.v, q[1])).collect::<Vec<_>>(),
            1e-7,
        )
    };
    let outer = lift(&p.outline.outer);
    if outer.len() < 3 {
        return None;
    }
    let mut bounds = vec![w.polygon_bound(&outer, true)];
    for hole in &p.outline.holes {
        let ring = lift(hole);
        if ring.len() >= 3 {
            bounds.push(w.polygon_bound(&ring, false));
        }
    }
    let normal = cross(&p.u, &p.v);
    let face = w.plane_face(&p.point, &normal, &p.u, &bounds);
    Some(w.add(format!("OPEN_SHELL('{}',(#{face}))", text(&p.id))))
}

fn cylinder_faces(w: &mut Writer, c: &CylinderPrim) -> Vec<usize> {
    let a = unit(&c.axis);
    let x = frame(&a).0;
    let top = add(&c.base, &a, c.height);
    let (p1, p2) = (add(&c.base, &x, c.radius), add(&top, &x, c.radius));
    let (v1, v2) = (w.vertex(&p1), w.vertex(&p2));
    let low = w.circle_edge(v1, &c.base, &a, &x, c.radius);
    let high = w.circle_edge(v2, &top, &a, &x, c.radius);
    let seam = w.line_edge(v1, v2, &p1, &p2);
    let ring =
        [w.oriented(low, true), w.oriented(seam, true), w.oriented(high, false), w.oriented(seam, false)];
    let side_bound = w.bound(&ring, true);
    let ax = w.placement(&c.base, &a, &x);
    let surface = w.add(format!("CYLINDRICAL_SURFACE('',#{ax},{})", real(c.radius)));
    let mut faces = vec![w.add(format!("ADVANCED_FACE('',(#{side_bound}),#{surface},.T.)"))];
    if c.solid {
        let down = [-a[0], -a[1], -a[2]];
        let e = w.oriented(low, false);
        let b = w.bound(&[e], true);
        faces.push(w.plane_face(&c.base, &down, &x, &[b]));
        let e = w.oriented(high, true);
        let b = w.bound(&[e], true);
        faces.push(w.plane_face(&top, &a, &x, &[b]));
    }
    faces
}

fn sphere_face(w: &mut Writer, s: &SpherePrim) -> usize {
    let pole = w.vertex(&add(&s.center, &[0., 0., 1.], -s.radius));
    let l = w.add(format!("VERTEX_LOOP('',#{pole})"));
    let b = w.add(format!("FACE_BOUND('',#{l},.T.)"));
    let ax = w.placement(&s.center, &[0., 0., 1.], &[1., 0., 0.]);
    let surface = w.add(format!("SPHERICAL_SURFACE('',#{ax},{})", real(s.radius)));
    w.add(format!("ADVANCED_FACE('',(#{b}),#{surface},.T.)"))
}

/// Full-depth circular cut. The two rims belong both to the planar end faces
/// and to the inward-facing cylinder, with opposite orientation on each use.
fn bore(w: &mut Writer, lo: V3, hi: V3, z: V3, x: V3, r: f64) -> (usize, [usize; 2]) {
    let (a, b) = (add(&lo, &x, r), add(&hi, &x, r));
    let (va, vb) = (w.vertex(&a), w.vertex(&b));
    let low = w.circle_edge(va, &lo, &z, &x, r);
    let high = w.circle_edge(vb, &hi, &z, &x, r);
    let seam = w.line_edge(va, vb, &a, &b);
    let ring =
        [w.oriented(low, false), w.oriented(seam, true), w.oriented(high, true), w.oriented(seam, false)];
    let bound = w.bound(&ring, true);
    let ax = w.placement(&lo, &z, &x);
    let surface = w.add(format!("CYLINDRICAL_SURFACE('',#{ax},{})", real(r)));
    let wall = w.add(format!("ADVANCED_FACE('',(#{bound}),#{surface},.F.)"));
    let (bottom, top) = (w.oriented(low, true), w.oriented(high, false));
    (wall, [w.bound(&[bottom], false), w.bound(&[top], false)])
}

fn box_faces(w: &mut Writer, b: &BoxPrim, bore_radius: Option<f64>) -> Vec<usize> {
    let corner = |bits: usize| {
        let mut p = b.center;
        for m in 0..3 {
            p = add(&p, &b.axes[m], if bits >> m & 1 == 1 { b.size[m] / 2. } else { -b.size[m] / 2. });
        }
        p
    };
    let points: Vec<V3> = (0..8).map(corner).collect();
    let verts: Vec<usize> = points.iter().map(|p| w.vertex(p)).collect();
    let mut edges: HashMap<(usize, usize), usize> = HashMap::new();
    let mut faces = vec![];
    let holes = bore_radius.map(|radius| {
        let lo = add(&b.center, &b.axes[2], -b.size[2] / 2.);
        let hi = add(&b.center, &b.axes[2], b.size[2] / 2.);
        let (wall, rings) = bore(w, lo, hi, b.axes[2], b.axes[0], radius);
        faces.push(wall);
        rings
    });
    for m in 0..3 {
        let (o1, o2) = ((m + 1) % 3, (m + 2) % 3);
        for side in 0..2usize {
            let base = side << m;
            let mut ring = [base, base | 1 << o1, base | 1 << o1 | 1 << o2, base | 1 << o2];
            if side == 0 {
                ring.reverse();
            }
            let mut oriented = vec![];
            for i in 0..4 {
                let (from, to) = (ring[i], ring[(i + 1) % 4]);
                let key = (from.min(to), from.max(to));
                let edge = match edges.get(&key) {
                    Some(e) => *e,
                    None => {
                        let e = w.line_edge(verts[key.0], verts[key.1], &points[key.0], &points[key.1]);
                        edges.insert(key, e);
                        e
                    }
                };
                oriented.push(w.oriented(edge, from < to));
            }
            let bound = w.bound(&oriented, true);
            let outward = if side == 1 { b.axes[m] } else { [-b.axes[m][0], -b.axes[m][1], -b.axes[m][2]] };
            let mut bounds = vec![bound];
            if let (2, Some(rings)) = (m, holes) {
                bounds.push(rings[side]);
            }
            faces.push(w.plane_face(&points[ring[0]], &outward, &b.axes[o1], &bounds));
        }
    }
    faces
}

fn timestamp() -> String {
    let secs =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}", rem / 3600, rem % 3600 / 60, rem % 60)
}

pub fn write_step(model: &CadModel, name: &str) -> String {
    write_shapes(&model.primitives, name, None)
}

pub(crate) fn write_edge_box(b: BoxPrim, bore_radius: Option<f64>) -> String {
    write_shapes(&[Primitive::Box(b)], "edge-fit", bore_radius)
}

fn write_shapes(primitives: &[Primitive], name: &str, bore_radius: Option<f64>) -> String {
    let mut w = Writer { lines: vec![] };
    let app = w.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')".into());
    w.add(format!(
        "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app})"
    ));
    let product_context = w.add(format!("PRODUCT_CONTEXT('',#{app},'mechanical')"));
    let product = w.add(format!("PRODUCT('{0}','{0}','',(#{product_context}))", text(name)));
    w.add(format!("PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{product}))"));
    let formation = w.add(format!("PRODUCT_DEFINITION_FORMATION('','',#{product})"));
    let definition_context = w.add(format!("PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')"));
    let definition = w.add(format!("PRODUCT_DEFINITION('design','',#{formation},#{definition_context})"));
    let shape = w.add(format!("PRODUCT_DEFINITION_SHAPE('','',#{definition})"));
    let length = w.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) )".into());
    let angle = w.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )".into());
    let solid_angle = w.add("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )".into());
    let accuracy = w.add(format!("UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{length},'distance_accuracy_value','confusion accuracy')"));
    let context = w.add(format!(
        "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{accuracy})) GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{angle},#{solid_angle})) REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY') )"
    ));
    let origin = w.placement(&[0.; 3], &[0., 0., 1.], &[1., 0., 0.]);
    let root = w.add(format!("SHAPE_REPRESENTATION('',(#{origin}),#{context})"));
    w.add(format!("SHAPE_DEFINITION_REPRESENTATION(#{shape},#{root})"));
    let mut solids = vec![];
    let mut shells = vec![];
    for prim in primitives {
        match prim {
            Primitive::Plane(p) if p.part_of.is_none() => shells.extend(plane_shell(&mut w, p)),
            Primitive::Plane(_) => {}
            Primitive::Cylinder(c) => {
                let faces = cylinder_faces(&mut w, c);
                if c.solid {
                    let shell = w.add(format!("CLOSED_SHELL('',({}))", refs(&faces)));
                    solids.push(w.add(format!("MANIFOLD_SOLID_BREP('{}',#{shell})", text(&c.id))));
                } else {
                    shells.push(w.add(format!("OPEN_SHELL('{}',({}))", text(&c.id), refs(&faces))));
                }
            }
            Primitive::Sphere(s) => {
                let face = sphere_face(&mut w, s);
                let shell = w.add(format!("CLOSED_SHELL('',(#{face}))"));
                solids.push(w.add(format!("MANIFOLD_SOLID_BREP('{}',#{shell})", text(&s.id))));
            }
            Primitive::Box(b) => {
                let faces = box_faces(&mut w, b, bore_radius);
                let shell = w.add(format!("CLOSED_SHELL('',({}))", refs(&faces)));
                solids.push(w.add(format!("MANIFOLD_SOLID_BREP('{}',#{shell})", text(&b.id))));
            }
        }
    }
    if !solids.is_empty() {
        let rep =
            w.add(format!("ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{origin},{}),#{context})", refs(&solids)));
        w.add(format!("SHAPE_REPRESENTATION_RELATIONSHIP('','',#{root},#{rep})"));
    }
    if !shells.is_empty() {
        let surface = w.add(format!("SHELL_BASED_SURFACE_MODEL('',({}))", refs(&shells)));
        let rep =
            w.add(format!("MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#{origin},#{surface}),#{context})"));
        w.add(format!("SHAPE_REPRESENTATION_RELATIONSHIP('','',#{root},#{rep})"));
    }
    let mut out = String::from("ISO-10303-21;\nHEADER;\n");
    out.push_str("FILE_DESCRIPTION(('sight scan-to-CAD primitives'),'2;1');\n");
    out.push_str(&format!(
        "FILE_NAME('{}.step','{}',('sight'),(''),'sight {v}','sight {v}','');\n",
        text(name),
        timestamp(),
        v = env!("CARGO_PKG_VERSION")
    ));
    out.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n");
    for (i, line) in w.lines.iter().enumerate() {
        out.push_str(&format!("#{} = {line};\n", i + 1));
    }
    out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    out
}

#[derive(Clone, Debug, PartialEq)]
enum Arg {
    Ref(usize),
    Num(f64),
    Str(String),
    Enum(String),
    Unset,
    Derived,
    List(Vec<Arg>),
    Typed(String, Vec<Arg>),
}

struct Parser<'a> {
    s: &'a [u8],
    at: usize,
}

impl<'a> Parser<'a> {
    fn space(&mut self) {
        while self.at < self.s.len() && self.s[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.space();
        self.s.get(self.at).copied()
    }
    fn expect(&mut self, c: u8) -> crate::error::Result<()> {
        if self.peek() == Some(c) {
            self.at += 1;
            Ok(())
        } else {
            Err(crate::Error::Format(format!(
                "expected '{}' at byte {} of \"{}\"",
                c as char,
                self.at,
                String::from_utf8_lossy(self.s)
            )))
        }
    }
    fn name(&mut self) -> String {
        self.space();
        let start = self.at;
        while self.at < self.s.len() && (self.s[self.at].is_ascii_alphanumeric() || self.s[self.at] == b'_') {
            self.at += 1;
        }
        String::from_utf8_lossy(&self.s[start..self.at]).into_owned()
    }
    fn list(&mut self) -> crate::error::Result<Vec<Arg>> {
        self.expect(b'(')?;
        let mut out = vec![];
        if self.peek() == Some(b')') {
            self.at += 1;
            return Ok(out);
        }
        loop {
            out.push(self.arg()?);
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b')') => {
                    self.at += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(crate::Error::Format(format!(
                        "unbalanced list in \"{}\"",
                        String::from_utf8_lossy(self.s)
                    )))
                }
            }
        }
    }
    fn arg(&mut self) -> crate::error::Result<Arg> {
        let bad = |s: &[u8]| format!("cannot read value in \"{}\"", String::from_utf8_lossy(s));
        match self.peek().ok_or_else(|| bad(self.s))? {
            b'#' => {
                self.at += 1;
                let digits = self.name();
                Ok(digits.parse().map(Arg::Ref).map_err(|_| bad(self.s))?)
            }
            b'\'' => {
                self.at += 1;
                let mut out = String::new();
                loop {
                    let c = *self.s.get(self.at).ok_or_else(|| bad(self.s))?;
                    self.at += 1;
                    if c == b'\'' {
                        if self.s.get(self.at) == Some(&b'\'') {
                            self.at += 1;
                        } else {
                            return Ok(Arg::Str(out));
                        }
                    }
                    out.push(c as char);
                }
            }
            b'.' if self.s.get(self.at + 1).is_some_and(|c| c.is_ascii_alphabetic()) => {
                self.at += 1;
                let name = self.name();
                self.expect(b'.')?;
                Ok(Arg::Enum(name))
            }
            b'$' => {
                self.at += 1;
                Ok(Arg::Unset)
            }
            b'*' => {
                self.at += 1;
                Ok(Arg::Derived)
            }
            b'(' => self.list().map(Arg::List),
            c if c.is_ascii_alphabetic() => {
                let name = self.name();
                Ok(Arg::Typed(name, self.list()?))
            }
            _ => {
                let start = self.at;
                while self.at < self.s.len()
                    && matches!(self.s[self.at], b'0'..=b'9' | b'+' | b'-' | b'.' | b'E' | b'e')
                {
                    self.at += 1;
                }
                let word = String::from_utf8_lossy(&self.s[start..self.at]).into_owned();
                let number = word
                    .trim_end_matches('.')
                    .parse::<f64>()
                    .or_else(|_| word.replace(".E", ".0E").parse::<f64>());
                Ok(number.map(Arg::Num).map_err(|_| bad(self.s))?)
            }
        }
    }
}

fn statements(body: &str) -> crate::error::Result<Vec<String>> {
    let mut out = vec![];
    let mut current = String::new();
    let mut quoted = false;
    for c in body.chars() {
        if c == '\'' {
            quoted = !quoted;
        }
        if c == ';' && !quoted {
            out.push(std::mem::take(&mut current).trim().to_string());
        } else {
            current.push(c);
        }
    }
    if quoted || !current.trim().is_empty() {
        return Err("unterminated statement or string".into());
    }
    Ok(out)
}

type Instance = Vec<(String, Vec<Arg>)>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepCheck {
    pub entities: usize,
    pub counts: IndexMap<String, usize>,
    pub solids: usize,
    pub open_shells: usize,
    pub faces: usize,
}

const SCHEMA: &[(&str, &[&str])] = &[
    ("APPLICATION_CONTEXT", &["s"]),
    ("APPLICATION_PROTOCOL_DEFINITION", &["s", "s", "n", "#APPLICATION_CONTEXT"]),
    ("PRODUCT_CONTEXT", &["s", "#APPLICATION_CONTEXT", "s"]),
    ("PRODUCT", &["s", "s", "s", "L#PRODUCT_CONTEXT"]),
    ("PRODUCT_RELATED_PRODUCT_CATEGORY", &["s", "$", "L#PRODUCT"]),
    ("PRODUCT_DEFINITION_FORMATION", &["s", "s", "#PRODUCT"]),
    ("PRODUCT_DEFINITION_CONTEXT", &["s", "#APPLICATION_CONTEXT", "s"]),
    ("PRODUCT_DEFINITION", &["s", "s", "#PRODUCT_DEFINITION_FORMATION", "#PRODUCT_DEFINITION_CONTEXT"]),
    ("PRODUCT_DEFINITION_SHAPE", &["s", "s", "#PRODUCT_DEFINITION"]),
    ("SHAPE_DEFINITION_REPRESENTATION", &["#PRODUCT_DEFINITION_SHAPE", "#SHAPE_REPRESENTATION"]),
    ("SHAPE_REPRESENTATION", &["s", "L#AXIS2_PLACEMENT_3D", "#GEOMETRIC_REPRESENTATION_CONTEXT"]),
    (
        "ADVANCED_BREP_SHAPE_REPRESENTATION",
        &["s", "L#AXIS2_PLACEMENT_3D|MANIFOLD_SOLID_BREP", "#GEOMETRIC_REPRESENTATION_CONTEXT"],
    ),
    (
        "MANIFOLD_SURFACE_SHAPE_REPRESENTATION",
        &["s", "L#AXIS2_PLACEMENT_3D|SHELL_BASED_SURFACE_MODEL", "#GEOMETRIC_REPRESENTATION_CONTEXT"],
    ),
    (
        "SHAPE_REPRESENTATION_RELATIONSHIP",
        &[
            "s",
            "s",
            "#SHAPE_REPRESENTATION",
            "#ADVANCED_BREP_SHAPE_REPRESENTATION|MANIFOLD_SURFACE_SHAPE_REPRESENTATION",
        ],
    ),
    ("UNCERTAINTY_MEASURE_WITH_UNIT", &["$", "#LENGTH_UNIT", "s", "s"]),
    ("LENGTH_UNIT", &[]),
    ("PLANE_ANGLE_UNIT", &[]),
    ("SOLID_ANGLE_UNIT", &[]),
    ("NAMED_UNIT", &["*"]),
    ("SI_UNIT", &["$", "e"]),
    ("GEOMETRIC_REPRESENTATION_CONTEXT", &["n"]),
    ("GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT", &["L#UNCERTAINTY_MEASURE_WITH_UNIT"]),
    ("GLOBAL_UNIT_ASSIGNED_CONTEXT", &["L#NAMED_UNIT"]),
    ("REPRESENTATION_CONTEXT", &["s", "s"]),
    ("CARTESIAN_POINT", &["s", "3"]),
    ("DIRECTION", &["s", "3"]),
    ("VECTOR", &["s", "#DIRECTION", "r"]),
    ("LINE", &["s", "#CARTESIAN_POINT", "#VECTOR"]),
    ("CIRCLE", &["s", "#AXIS2_PLACEMENT_3D", "r"]),
    ("AXIS2_PLACEMENT_3D", &["s", "#CARTESIAN_POINT", "#DIRECTION", "#DIRECTION"]),
    ("PLANE", &["s", "#AXIS2_PLACEMENT_3D"]),
    ("CYLINDRICAL_SURFACE", &["s", "#AXIS2_PLACEMENT_3D", "r"]),
    ("SPHERICAL_SURFACE", &["s", "#AXIS2_PLACEMENT_3D", "r"]),
    ("VERTEX_POINT", &["s", "#CARTESIAN_POINT"]),
    ("EDGE_CURVE", &["s", "#VERTEX_POINT", "#VERTEX_POINT", "#LINE|CIRCLE", "b"]),
    ("ORIENTED_EDGE", &["s", "*", "*", "#EDGE_CURVE", "b"]),
    ("EDGE_LOOP", &["s", "L#ORIENTED_EDGE"]),
    ("VERTEX_LOOP", &["s", "#VERTEX_POINT"]),
    ("FACE_OUTER_BOUND", &["s", "#EDGE_LOOP|VERTEX_LOOP", "b"]),
    ("FACE_BOUND", &["s", "#EDGE_LOOP|VERTEX_LOOP", "b"]),
    (
        "ADVANCED_FACE",
        &["s", "L#FACE_OUTER_BOUND|FACE_BOUND", "#PLANE|CYLINDRICAL_SURFACE|SPHERICAL_SURFACE", "b"],
    ),
    ("OPEN_SHELL", &["s", "L#ADVANCED_FACE"]),
    ("CLOSED_SHELL", &["s", "L#ADVANCED_FACE"]),
    ("MANIFOLD_SOLID_BREP", &["s", "#CLOSED_SHELL"]),
    ("SHELL_BASED_SURFACE_MODEL", &["s", "L#OPEN_SHELL|CLOSED_SHELL"]),
];

struct File {
    instances: HashMap<usize, Instance>,
}

impl File {
    fn is(&self, id: usize, name: &str) -> bool {
        self.instances.get(&id).is_some_and(|inst| inst.iter().any(|(n, _)| n == name))
    }
    fn args(&self, id: usize, name: &str) -> crate::error::Result<&Vec<Arg>> {
        Ok(self
            .instances
            .get(&id)
            .and_then(|inst| inst.iter().find(|(n, _)| n == name))
            .map(|(_, a)| a)
            .ok_or_else(|| format!("#{id} is not a {name}"))?)
    }
    fn reference(&self, id: usize, name: &str, at: usize) -> crate::error::Result<usize> {
        match self.args(id, name)?.get(at) {
            Some(Arg::Ref(r)) => Ok(*r),
            _ => Err(crate::Error::Format(format!("#{id} {name} attribute {at} is not a reference"))),
        }
    }
    fn number(&self, id: usize, name: &str, at: usize) -> crate::error::Result<f64> {
        match self.args(id, name)?.get(at) {
            Some(Arg::Num(v)) => Ok(*v),
            _ => Err(crate::Error::Format(format!("#{id} {name} attribute {at} is not a number"))),
        }
    }
    fn flag(&self, id: usize, name: &str, at: usize) -> crate::error::Result<bool> {
        match self.args(id, name)?.get(at) {
            Some(Arg::Enum(v)) => Ok(v == "T"),
            _ => Err(crate::Error::Format(format!("#{id} {name} attribute {at} is not a logical"))),
        }
    }
    fn list(&self, id: usize, name: &str, at: usize) -> crate::error::Result<Vec<usize>> {
        match self.args(id, name)?.get(at) {
            Some(Arg::List(items)) => items
                .iter()
                .map(|a| {
                    if let Arg::Ref(r) = a {
                        Ok(*r)
                    } else {
                        Err(crate::Error::Format(format!("#{id} {name} list holds a non-reference")))
                    }
                })
                .collect(),
            _ => Err(crate::Error::Format(format!("#{id} {name} attribute {at} is not a list"))),
        }
    }
    fn triple(&self, id: usize, name: &str) -> crate::error::Result<V3> {
        match self.args(id, name)?.get(1) {
            Some(Arg::List(items)) if items.len() == 3 => {
                let mut v = [0.; 3];
                for (k, a) in items.iter().enumerate() {
                    v[k] = if let Arg::Num(x) = a {
                        *x
                    } else {
                        return Err(crate::Error::Format(format!("#{id} {name} holds a non-number")));
                    };
                }
                Ok(v)
            }
            _ => Err(crate::Error::Format(format!("#{id} {name} does not hold three coordinates"))),
        }
    }
    fn vertex(&self, id: usize) -> crate::error::Result<V3> {
        self.triple(self.reference(id, "VERTEX_POINT", 1)?, "CARTESIAN_POINT")
    }
    fn placement(&self, id: usize) -> crate::error::Result<(V3, V3, V3)> {
        let o = self.triple(self.reference(id, "AXIS2_PLACEMENT_3D", 1)?, "CARTESIAN_POINT")?;
        let z = self.triple(self.reference(id, "AXIS2_PLACEMENT_3D", 2)?, "DIRECTION")?;
        let x = self.triple(self.reference(id, "AXIS2_PLACEMENT_3D", 3)?, "DIRECTION")?;
        if dot(&z, &x).abs() > 1e-6 {
            return Err(crate::Error::Format(format!(
                "#{id} AXIS2_PLACEMENT_3D axis and reference direction are not perpendicular"
            )));
        }
        Ok((o, z, x))
    }
    fn ends(&self, oriented: usize) -> crate::error::Result<(usize, usize, usize, bool)> {
        let edge = self.reference(oriented, "ORIENTED_EDGE", 3)?;
        let forward = self.flag(oriented, "ORIENTED_EDGE", 4)?;
        let (a, b) = (self.reference(edge, "EDGE_CURVE", 1)?, self.reference(edge, "EDGE_CURVE", 2)?);
        Ok(if forward { (a, b, edge, true) } else { (b, a, edge, false) })
    }
    fn on_surface(&self, surface: usize, p: &V3, eps: f64) -> crate::error::Result<bool> {
        let inst = &self.instances[&surface];
        let name = inst[0].0.as_str();
        let (o, z, _) = self.placement(self.reference(surface, name, 1)?)?;
        let d = sub(p, &o);
        Ok(match name {
            "PLANE" => dot(&d, &z).abs() <= eps,
            "CYLINDRICAL_SURFACE" => {
                (norm(&add(&d, &z, -dot(&d, &z))) - self.number(surface, name, 2)?).abs() <= eps
            }
            _ => (norm(&d) - self.number(surface, name, 2)?).abs() <= eps,
        })
    }
}

fn check_attribute(
    file: &File,
    id: usize,
    name: &str,
    at: usize,
    spec: &str,
    arg: &Arg,
) -> crate::error::Result<()> {
    let wrong = |what: &str| {
        Err(crate::Error::Format(format!(
            "#{id} {name} attribute {} should be {what}, found {arg:?}",
            at + 1
        )))
    };
    let target = |r: usize, allowed: &str| -> crate::error::Result<()> {
        if !file.instances.contains_key(&r) {
            return Err(crate::Error::Format(format!("#{id} {name} refers to #{r}, which is not defined")));
        }
        if !allowed.split('|').any(|a| file.is(r, a)) {
            return Err(crate::Error::Format(format!(
                "#{id} {name} attribute {} refers to #{r}, which is not a {allowed}",
                at + 1
            )));
        }
        Ok(())
    };
    match (spec, arg) {
        ("$", _) | ("s", Arg::Str(_)) | ("*", Arg::Derived) | ("n", Arg::Num(_)) | ("e", Arg::Enum(_)) => {
            Ok(())
        }
        ("r", Arg::Num(v)) if *v > 0. && v.is_finite() => Ok(()),
        ("b", Arg::Enum(v)) if v == "T" || v == "F" => Ok(()),
        ("3", Arg::List(items))
            if items.len() == 3 && items.iter().all(|i| matches!(i, Arg::Num(v) if v.is_finite())) =>
        {
            Ok(())
        }
        (s, Arg::Ref(r)) if s.starts_with('#') => target(*r, &s[1..]),
        (s, Arg::List(items)) if s.starts_with("L#") && !items.is_empty() => {
            for item in items {
                match item {
                    Arg::Ref(r) => target(*r, &s[2..])?,
                    _ => return wrong("a list of references"),
                }
            }
            Ok(())
        }
        ("s", _) => wrong("a string"),
        ("r", _) => wrong("a positive real"),
        ("b", _) => wrong(".T. or .F."),
        ("3", _) => wrong("three reals"),
        _ => wrong(spec),
    }
}

pub fn check_step(source: &str) -> crate::error::Result<StepCheck> {
    let trimmed = source.trim();
    if !trimmed.starts_with("ISO-10303-21;") || !trimmed.ends_with("END-ISO-10303-21;") {
        return Err("missing ISO-10303-21 envelope".into());
    }
    let header_at = trimmed.find("HEADER;").ok_or("no HEADER section")?;
    let data_at = trimmed.find("DATA;").ok_or("no DATA section")?;
    let header = &trimmed[header_at + 7..data_at];
    let header_statements =
        statements(header.trim_end().strip_suffix("ENDSEC;").ok_or("HEADER section is not closed")?)?;
    for needed in ["FILE_DESCRIPTION", "FILE_NAME", "FILE_SCHEMA"] {
        let found = header_statements
            .iter()
            .find(|s| s.starts_with(needed))
            .ok_or_else(|| format!("header has no {needed}"))?;
        let mut p = Parser { s: found.as_bytes(), at: 0 };
        p.name();
        let args = p.list()?;
        let expected = match needed {
            "FILE_DESCRIPTION" => 2,
            "FILE_NAME" => 7,
            _ => 1,
        };
        if args.len() != expected {
            return Err(crate::Error::Format(format!(
                "{needed} has {} attributes, expected {expected}",
                args.len()
            )));
        }
    }
    let body = trimmed[data_at + 5..]
        .strip_suffix("END-ISO-10303-21;")
        .unwrap_or("")
        .trim_end()
        .strip_suffix("ENDSEC;")
        .ok_or("DATA section is not closed")?;
    let mut file = File { instances: HashMap::new() };
    let mut order = vec![];
    for st in statements(body)? {
        let mut p = Parser { s: st.as_bytes(), at: 0 };
        p.expect(b'#')?;
        let id: usize = p.name().parse().map_err(|_| format!("bad instance name in \"{st}\""))?;
        p.expect(b'=')?;
        let mut parts: Instance = vec![];
        if p.peek() == Some(b'(') {
            p.at += 1;
            while p.peek() != Some(b')') {
                let name = p.name();
                if name.is_empty() {
                    return Err(crate::Error::Format(format!("bad complex instance \"{st}\"")));
                }
                let args = p.list()?;
                parts.push((name, args));
            }
            p.at += 1;
        } else {
            let name = p.name();
            let args = p.list()?;
            parts.push((name, args));
        }
        if p.peek().is_some() {
            return Err(crate::Error::Format(format!("trailing text in \"{st}\"")));
        }
        if file.instances.insert(id, parts).is_some() {
            return Err(crate::Error::Format(format!("#{id} is defined twice")));
        }
        order.push(id);
    }
    let mut check = StepCheck { entities: order.len(), ..Default::default() };
    for id in &order {
        for (name, args) in &file.instances[id] {
            let spec = SCHEMA
                .iter()
                .find(|(n, _)| n == name)
                .ok_or_else(|| format!("#{id}: unknown entity {name}"))?
                .1;
            if spec.len() != args.len() {
                return Err(crate::Error::Format(format!(
                    "#{id} {name} has {} attributes, expected {}",
                    args.len(),
                    spec.len()
                )));
            }
            for (at, (s, a)) in spec.iter().zip(args).enumerate() {
                check_attribute(&file, *id, name, at, s, a)?;
            }
            *check.counts.entry(name.clone()).or_insert(0) += 1;
        }
    }
    let mut scale: f64 = 1.;
    for id in &order {
        if file.is(*id, "CARTESIAN_POINT") {
            scale = file.triple(*id, "CARTESIAN_POINT")?.iter().fold(scale, |m, v| m.max(v.abs()));
        }
    }
    let eps = 1e-6 * scale;
    for id in &order {
        if file.is(*id, "DIRECTION") && (norm(&file.triple(*id, "DIRECTION")?) - 1.).abs() > 1e-6 {
            return Err(crate::Error::Format(format!("#{id} DIRECTION is not a unit vector")));
        }
        if file.is(*id, "EDGE_CURVE") {
            let (a, b) = (
                file.vertex(file.reference(*id, "EDGE_CURVE", 1)?)?,
                file.vertex(file.reference(*id, "EDGE_CURVE", 2)?)?,
            );
            let curve = file.reference(*id, "EDGE_CURVE", 3)?;
            if file.is(curve, "LINE") {
                let start = file.triple(file.reference(curve, "LINE", 1)?, "CARTESIAN_POINT")?;
                let vector = file.reference(curve, "LINE", 2)?;
                let dir = file.triple(file.reference(vector, "VECTOR", 1)?, "DIRECTION")?;
                let span = sub(&b, &a);
                if norm(&span) <= eps {
                    return Err(crate::Error::Format(format!(
                        "#{id} EDGE_CURVE on a line has coincident ends"
                    )));
                }
                let off = |p: &V3| norm(&cross(&sub(p, &start), &dir));
                if off(&a) > eps || off(&b) > eps || dot(&span, &dir) <= 0. {
                    return Err(crate::Error::Format(format!(
                        "#{id} EDGE_CURVE vertices do not lie along its LINE"
                    )));
                }
            } else {
                let (o, z, _) = file.placement(file.reference(curve, "CIRCLE", 1)?)?;
                let r = file.number(curve, "CIRCLE", 2)?;
                for p in [a, b] {
                    let d = sub(&p, &o);
                    if dot(&d, &z).abs() > eps || (norm(&d) - r).abs() > eps {
                        return Err(crate::Error::Format(format!(
                            "#{id} EDGE_CURVE vertex is off its CIRCLE"
                        )));
                    }
                }
            }
        }
        if file.is(*id, "EDGE_LOOP") {
            let edges = file.list(*id, "EDGE_LOOP", 1)?;
            for i in 0..edges.len() {
                let (here, next) = (file.ends(edges[i])?, file.ends(edges[(i + 1) % edges.len()])?);
                if here.1 != next.0 {
                    return Err(crate::Error::Format(format!(
                        "#{id} EDGE_LOOP is not closed between edges {} and {}",
                        i + 1,
                        (i + 1) % edges.len() + 1
                    )));
                }
            }
        }
        if file.is(*id, "ADVANCED_FACE") {
            check.faces += 1;
            let surface = file.reference(*id, "ADVANCED_FACE", 2)?;
            let bounds = file.list(*id, "ADVANCED_FACE", 1)?;
            if bounds.iter().filter(|b| file.is(**b, "FACE_OUTER_BOUND")).count() > 1 {
                return Err(crate::Error::Format(format!(
                    "#{id} ADVANCED_FACE has more than one outer bound"
                )));
            }
            for b in bounds {
                let name = if file.is(b, "FACE_OUTER_BOUND") { "FACE_OUTER_BOUND" } else { "FACE_BOUND" };
                let l = file.reference(b, name, 1)?;
                let vertices = if file.is(l, "VERTEX_LOOP") {
                    vec![file.reference(l, "VERTEX_LOOP", 1)?]
                } else {
                    file.list(l, "EDGE_LOOP", 1)?
                        .iter()
                        .map(|e| file.ends(*e).map(|x| x.0))
                        .collect::<Result<_, _>>()?
                };
                for v in vertices {
                    if !file.on_surface(surface, &file.vertex(v)?, eps)? {
                        return Err(crate::Error::Format(format!(
                            "#{id} ADVANCED_FACE vertex #{v} is off its surface"
                        )));
                    }
                }
            }
        }
        if file.is(*id, "OPEN_SHELL") {
            check.open_shells += 1;
        }
        if file.is(*id, "MANIFOLD_SOLID_BREP") {
            check.solids += 1;
        }
        if file.is(*id, "CLOSED_SHELL") {
            let mut uses: HashMap<usize, (usize, usize)> = HashMap::new();
            for face in file.list(*id, "CLOSED_SHELL", 1)? {
                for b in file.list(face, "ADVANCED_FACE", 1)? {
                    let name = if file.is(b, "FACE_OUTER_BOUND") { "FACE_OUTER_BOUND" } else { "FACE_BOUND" };
                    let l = file.reference(b, name, 1)?;
                    if file.is(l, "VERTEX_LOOP") {
                        continue;
                    }
                    for e in file.list(l, "EDGE_LOOP", 1)? {
                        let (_, _, edge, forward) = file.ends(e)?;
                        let u = uses.entry(edge).or_insert((0, 0));
                        if forward {
                            u.0 += 1;
                        } else {
                            u.1 += 1;
                        }
                    }
                }
            }
            if let Some((edge, u)) = uses.iter().find(|(_, u)| **u != (1, 1)) {
                return Err(crate::Error::Format(format!("#{id} CLOSED_SHELL is not watertight: edge #{edge} is used {} times forward and {} reversed", u.0, u.1)));
            }
        }
    }
    for needed in [
        "PRODUCT",
        "PRODUCT_DEFINITION",
        "SHAPE_DEFINITION_REPRESENTATION",
        "GEOMETRIC_REPRESENTATION_CONTEXT",
    ] {
        if check.counts.get(needed).copied().unwrap_or(0) != 1 {
            return Err(crate::Error::Format(format!("expected exactly one {needed}")));
        }
    }
    Ok(check)
}
