use sight::json::{json, Value};
use sight::{cli::Ctx, priors::Priors, proof::run};
use std::{
    io::Write,
    process::{Command, Stdio},
};

fn fixture() -> Value {
    sight::json::from_str(include_str!("../web/prove.json")).unwrap()
}

#[test]
fn independent_witnesses_and_interval_decisions() {
    let mut req = fixture();
    let r = run(req.clone()).unwrap();
    assert_eq!(r["status"], "conditional", "{r}");
    assert_eq!(r["witnesses"][0]["status"], "rejected");
    assert_eq!(r["witnesses"][0]["weight"], 0.0);
    assert!(r["witnesses"][0]["mahalanobis"].as_f64().unwrap() > 15.);
    assert_eq!(r["witnesses"][1]["status"], "compatible");
    assert_eq!(r["witnesses"][2]["status"], "compatible");
    assert_eq!(r["measurements"][0]["decision"], "indeterminate");
    req["proposals"][1]["points"] = json!(["p0", "p1", "p2"]);
    req["proposals"][2]["xy"] = json!([88., 72.]);
    req["limits"][0]["toleranceM"] = json!(0.1);
    let other = run(req.clone()).unwrap();
    assert_eq!(other["witnesses"][2]["status"], "rejected");
    assert_eq!(other["measurements"][0]["decision"], "within");
    assert_eq!(other["measurements"][0]["interval"], r["measurements"][0]["interval"]);
    req["limits"][0]["nominalM"] = json!(4.);
    req["proposals"][1]["points"] = json!(["p0", "p1", "p3"]);
    let other = run(req).unwrap();
    assert_eq!(other["measurements"][0]["decision"], "outside");
    assert_eq!(other["witnesses"][1]["status"], "rejected");
}

#[test]
fn descriptors_must_be_distinct_and_pass_projective_check() {
    let mut req = fixture();
    req["proposals"] = json!([]);
    req["matches"] = json!([{"source":"embedding","view":"b","sigmaPx":0.5,
 "anchors":{"p7":[1,0],"p0":[0,1]},
 "candidates":[{"xy":[55,90],"descriptor":[1,0]},{"xy":[112,12],"descriptor":[0,1]}]}]);
    let result = run(req.clone()).unwrap();
    assert_eq!(result["witnesses"][0]["status"], "rejected");
    req["matches"][0]["candidates"][1]["descriptor"] = json!([1, 0]);
    let result = run(req).unwrap();
    assert_eq!(result["witnesses"], json!([]));
    assert_eq!(result["skipped"][0]["point"], "p7");
}

#[test]
fn no_self_anchoring_no_duplicate_evidence() {
    let mut r = fixture();
    r["scene"]["rects"] = json!([]);
    assert_eq!(run(r).unwrap()["status"], "unavailable");
    let mut r = fixture();
    r["scene"]["views"]["a"]["k1"] = Value::Null;
    assert_eq!(run(r).unwrap()["status"], "unavailable");
    let mut r = fixture();
    r["proposals"][2]["view"] = json!("a");
    assert!(run(r).is_err());
}

#[test]
fn mcp_and_stdin_agree() {
    let ctx = Ctx { priors: Priors::load(&[]).unwrap(), pretty: false, no_solve: false, full: false };
    for (cmd, input) in [
        ("prove", fixture()),
        ("motion", sight::json::from_str(include_str!("../web/motion.json")).unwrap()),
        ("capture", sight::json::from_str(include_str!("../web/capture.json")).unwrap()),
    ] {
        let req = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":format!("sight_{cmd}"),"arguments":input}});
        let m = sight::mcp::handle_request(&req, &ctx).unwrap();
        assert_eq!(m["result"]["isError"], false, "{m}");
        let mut child = Command::new(env!("CARGO_BIN_EXE_sight"))
            .args([cmd, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(input.to_string().as_bytes()).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
        let cli: Value = sight::json::from_slice(&out.stdout).unwrap();
        let mcp: Value = sight::json::from_str(&m["result"]["structuredContent"].to_string()).unwrap();
        assert_eq!(cli, mcp);
    }
}

#[test]
fn exact_gradients_agree_with_independent_differences() {
    let scene: sight::scene::Scene = sight::json::from_value(fixture()["scene"].take()).unwrap();
    let sizes = scene.views.iter().map(|(name, v)| (name.clone(), v.size.unwrap())).collect();
    let fit = sight::solve::fit(&scene, &sizes, &Priors::load(&[]).unwrap(), false, None).unwrap();
    for kind in ["distance", "plan", "rise", "height", "length"] {
        let mut measure = scene.measures[0].clone();
        measure.kind = kind.into();
        let (evaluate, _, _) = fit.measure_fn(&measure).unwrap();
        let analytic = fit.measurement_gradient(&measure).unwrap();
        let numeric = fit.grad(&*evaluate);
        for (a, b) in analytic.iter().zip(numeric) {
            assert!((a - b).abs() < 1e-8, "{kind} {a} vs {b}");
        }
    }
}

#[test]
fn kernel_errors_distinguish_schema_from_solver_refusal() {
    use sight::kernel::{Job, KernelError};
    assert!(matches!(Job::decode("missing", json!({})), Err(KernelError::Unsupported(_))));
    assert!(matches!(
        Job::decode("prove", json!({"scene":{},"proposals":[{"kind":"mystery"}]})),
        Err(KernelError::InvalidRequest(_))
    ));
    let invalid = Job::decode("capture", json!({"scene":{},"maxStepM":-1})).unwrap();
    assert!(matches!(invalid.execute(), Err(KernelError::Rejected { command: "capture", .. })));
}

fn compare_reports(input: Value) -> (Value, Value) {
    let scene: sight::scene::Scene = sight::json::from_value(input).unwrap();
    let sizes = scene.views.iter().map(|(id, v)| (id.clone(), v.size.unwrap())).collect();
    let priors = Priors::load(&[]).unwrap();
    let report = sight::solve::report(&scene, &sizes, &priors, false).unwrap().json;
    let explanation = sight::solve::explain(&scene, &sizes, &priors, None).unwrap();
    for (i, m) in report["measures"].as_array().unwrap().iter().enumerate() {
        for field in ["errorM", "errorDeg", "value", "subInchReady", "subInch", "cannotTell"] {
            assert_eq!(m[field], explanation["explain"][i][field], "{field}");
        }
    }
    (report, explanation)
}

fn assert_fit_withholds(measure: &Value) {
    assert_eq!(measure["subInchReady"], false);
    let why = measure["subInch"]["withheld"].as_str().unwrap();
    assert!(why.starts_with("the fit does not support"), "{measure}");
}

#[test]
fn scale_contradiction_is_order_and_direction_independent() {
    let mut input = fixture();
    let scene = &mut input["scene"];
    scene["rects"] = json!([]);
    scene["bars"] = json!([
        {"name":"container","a":"p0","b":"p1","length":6.058,"sigma":0.005},
        {"name":"truck","a":"p1","b":"p0","length":4.800,"sigma":0.010}
    ]);
    for _ in 0..2 {
        let result = run(json!({"scene":scene})).unwrap();
        assert_eq!(result["status"], "unavailable");
        assert_eq!(result["errorCode"], "scale_conflict");
        let witness = &result["witness"];
        let expected = (6.058_f64 - 4.800) / 0.005_f64.hypot(0.010);
        assert!((witness["combinedSigma"].as_f64().unwrap() - expected).abs() < 1e-9);
        let readings = witness["readings"].as_array().unwrap();
        assert_eq!(readings.len(), 2);
        assert!(readings.iter().any(|r| r["name"] == "truck" && r["lengthM"].as_f64() == Some(4.8)));
        let why = result["reason"].as_str().unwrap();
        for term in ["conflicting scale", "container", "truck", "112.52"] {
            assert!(why.contains(term), "{why}");
        }
        scene["bars"].as_array_mut().unwrap().reverse();
    }
}

#[test]
fn zero_covariance_cannot_certify_and_explain_uses_report_error() {
    let mut scene = fixture()["scene"].take();
    let clean = compare_reports(scene.clone()).0;
    // The fit supports a claim; only held-out checks are missing.
    let why = clean["measures"][0]["subInch"]["withheld"].as_str().unwrap();
    assert!(why.contains("0 independent held-out checks"), "{clean}");
    scene["measures"][0]["b"] = json!("p4");
    let (report, explain) = compare_reports(scene);
    assert_fit_withholds(&report["measures"][0]);
    assert!(explain["explain"][0]["errorM"].is_null());
    assert!(explain["explain"][0]["value"].is_null());
}

#[test]
fn single_catalog_bar_is_flagged_even_with_low_residuals() {
    let mut scene = fixture()["scene"].take();
    scene["rects"] = json!([]);
    scene["level"] = json!({"floor":["p0","p1","p2","p3"]});
    scene["bars"] = json!([{"a":"p0","b":"p1","length":"pickup-f150-supercrew-55.wheelbase","sigma":0.001}]);
    let (report, explain) = compare_reports(scene);
    assert!(report["warnings"].to_string().contains("UNVERIFIED OBJECT SCALE"));
    assert_fit_withholds(&explain["explain"][0]);
}

#[test]
fn unresolved_depth_blocks_readiness_even_with_small_positive_sigma() {
    let mut scene = fixture()["scene"].take();
    // p7 now has only one ray. The other points still constrain the diagonal.
    scene["points"]["p7"].as_object_mut().unwrap().remove("c");
    let (report, _) = compare_reports(scene);
    let measurement = &report["measures"][0];
    let sigma = measurement["errorM"].as_f64().unwrap();
    assert!(sigma > 0.0 && sigma < 0.025);
    assert_fit_withholds(measurement);
}

#[test]
fn uncertainty_preserves_invalid_derivatives() {
    let scene: sight::scene::Scene = sight::json::from_value(fixture()["scene"].take()).unwrap();
    let sizes = scene.views.iter().map(|(name, v)| (name.clone(), v.size.unwrap())).collect();
    let fitted = sight::solve::fit(&scene, &sizes, &Priors::load(&[]).unwrap(), false, None).unwrap();
    assert!(fitted.error(&|_| f64::NAN).is_nan());
    assert!(fitted.error(&|_| f64::INFINITY).is_nan());
    assert!(fitted.parameter_error(fitted.p.len()).is_nan());
    assert!(fitted.cov_mul(&[]).is_none());
    let index = fitted.prob.xo;
    let numeric = fitted.error(&|p| p[index]);
    assert!((fitted.parameter_error(index) - numeric).abs() < 1e-7);
}

#[test]
fn bounded_systematic_scale_changes_the_decision_without_hiding_random_noise() {
    let mut input = fixture();
    let measurement = &run(input.clone()).unwrap()["measurements"][0];
    let nominal = measurement["value"].as_f64().unwrap();
    let noise = measurement["twoSigma"].as_f64().unwrap();
    input["limits"][0]["nominalM"] = json!(nominal);
    input["limits"][0]["toleranceM"] = json!(noise + 0.001);
    assert_eq!(run(input.clone()).unwrap()["measurements"][0]["decision"], "within");
    input["scaleBiasBound"] = json!(0.01);
    let guarded = &run(input.clone()).unwrap()["measurements"][0];
    assert_eq!(guarded["decision"], "indeterminate");
    assert_eq!(guarded["twoSigma"], measurement["twoSigma"]);
    let interval = &guarded["interval"];
    assert!((interval[0].as_f64().unwrap() * 1.01 - (nominal - noise)).abs() < 1e-12);
    assert!((interval[1].as_f64().unwrap() * 0.99 - (nominal + noise)).abs() < 1e-12);
    for bad in [-0.01, 1., 1.5] {
        input["scaleBiasBound"] = json!(bad);
        assert!(run(input.clone()).is_err());
    }
}
