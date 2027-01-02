//! Field of view of a capture, read from the lens records of `runtime.captureDiagnostics`.
use super::util::median;
use crate::json::Value;

/// Tangent of half the horizontal field of view, as the median over registered views.
/// Records written before `imagePx` existed give the principal point, which sits near the centre.
pub fn half_width(diagnostics: &Value) -> Option<f64> {
    let mut halves: Vec<f64> = diagnostics["views"]
        .as_array()?
        .iter()
        .filter_map(|v| {
            let lens = &v["lens"];
            let focal = lens["focalPx"][0].as_f64()?;
            let half = match lens["imagePx"][0].as_f64() {
                Some(w) if w > 0. => 0.5 * w,
                _ => lens["principalPx"][0].as_f64()?,
            };
            let t = half / focal;
            (focal > 0. && (0.01..10.).contains(&t)).then_some(t)
        })
        .collect();
    (!halves.is_empty()).then(|| median(&mut halves))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::json;

    #[test]
    fn reads_the_field_of_view_from_lens_records() {
        let lens = |l: Value| json!({"views":[{"lens":null},{"lens":l}]});
        let full = lens(json!({"focalPx":[2000.,2000.],"principalPx":[700.,100.],"imagePx":[2000,1000]}));
        assert_eq!(half_width(&full), Some(0.5));
        let old = lens(json!({"focalPx":[1000.,1000.],"principalPx":[640.,360.]}));
        assert_eq!(half_width(&old), Some(0.64));
        assert_eq!(half_width(&lens(json!({"focalPx":[0.,0.],"principalPx":[640.,360.]}))), None);
        assert_eq!(half_width(&Value::Null), None);
    }
}
