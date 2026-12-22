//! Prints what `src/edge_cad_tests.blood` asserts.
use sight::edge_cad::run;
use sight::geom::Camera;
use sight::image::{save_png, Img};
use sight::json::{json, Value};

const DIR: &str = "/tmp/sight_edge_cad_tests";

fn render(cam: Camera) -> Img {
    let mut img = Img::new(320, 320, [16; 3]);
    let eye = cam.center();
    let half = [0.12, 0.09, 0.04];
    for y in 0..320 {
        for x in 0..320 {
            let ray = cam.ray(&[x as f64, y as f64]);
            let (mut lo, mut hi) = (0.0_f64, f64::INFINITY);
            for k in 0..3 {
                let a = (-half[k] - eye[k]) / ray[k];
                let b = (half[k] - eye[k]) / ray[k];
                lo = lo.max(a.min(b));
                hi = hi.min(a.max(b));
            }
            if lo < hi && (eye[0] + lo * ray[0]).hypot(eye[1] + lo * ray[1]) >= 0.032 {
                img.set(x, y, [240; 3]);
            }
        }
    }
    img
}

fn line(name: &str, value: String) {
    println!("{name}\t{value}");
}
fn show(name: &str, input: Value) {
    match run(input) {
        Ok(v) => line(name, sight::json::to_string(&v).unwrap()),
        Err(e) => line(name, format!("error: {e}")),
    }
}

fn main() {
    let _ = std::fs::remove_dir_all(DIR);
    std::fs::create_dir(DIR).unwrap();
    let mut views = vec![];
    for (i, eye) in [[0.24, 0.18, 0.6], [-0.28, 0.2, 0.55], [0.21, -0.32, 0.52]].into_iter().enumerate() {
        let camera = Camera::look_at(eye, [0.; 3], 610., 160., 160.);
        let image = format!("{DIR}/{i}.png");
        let img = render(camera);
        line(
            &format!("hash{i}"),
            img.px.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3)).to_string(),
        );
        save_png(&img, &image).unwrap();
        views.push(json!({"camera":camera,"image":image}));
    }
    let base = json!({"views":views,"centerM":[0.001,-0.002,0.001],"sizeM":[0.244,0.178,0.082],
        "sigmaPx":0.6,"boreDiameterM":0.068,"stepPath":format!("{DIR}/fit.step"),
        "qc":{"nominalM":[0.24,0.18,0.08,0.09],"toleranceM":[0.008,0.008,0.008,0.003]}});
    show("full", base.clone());
    show("again", base.clone());
    let with = |edit: &dyn Fn(&mut Value)| {
        let mut v = base.clone();
        v["stepPath"] = Value::Null;
        edit(&mut v);
        v
    };
    show("uncertain", with(&|v| v["scaleSigmaRel"] = json!(0.03)));
    show("dominated", with(&|v| v["scaleSigmaRel"] = json!(0.6)));
    show("tight", with(&|v| v["sigmaPx"] = json!(0.1)));
    show("box", with(&|v| {
        v["boreDiameterM"] = Value::Null;
        v["qc"] = Value::Null;
    }));
    show("far", with(&|v| v["centerM"] = json!([0.2, 0.2, 0.0])));
    show("behind", with(&|v| v["sizeM"] = json!([5.0, 5.0, 5.0])));
    show("scale_range", with(&|v| v["scaleSigmaRel"] = json!(1.0)));
    show("sigma_range", with(&|v| v["sigmaPx"] = json!(3.0)));
    show("one_view", with(&|v| v["views"] = json!([views[0].clone()])));
    show("bore_big", with(&|v| v["boreDiameterM"] = json!(0.2)));
    show("tiny", with(&|v| v["sizeM"] = json!([0.0, 0.1, 0.1])));
    show("qc_short", with(&|v| v["qc"]["nominalM"] = json!([1, 1, 1])));
    show("qc_zero", with(&|v| v["qc"]["toleranceM"] = json!([1, 1, 1, 0])));
    show("camera", with(&|v| v["views"][1]["camera"]["f"] = json!(0)));
    show("same_image", with(&|v| v["views"][1]["image"] = v["views"][0]["image"].clone()));
    show("same_center", with(&|v| v["views"][1]["camera"] = v["views"][0]["camera"].clone()));
    show("no_file", with(&|v| v["views"][1]["image"] = json!(format!("{DIR}/none.png"))));
    show("unknown", with(&|v| v["extra"] = json!(1)));
    show("unknown_view", with(&|v| v["views"][0]["extra"] = json!(1)));
    let _ = std::fs::remove_dir_all(DIR);
}
