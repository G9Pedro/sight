# Testing proposed geometry

From a source checkout, build the native CLI with `cargo build --locked --release`. Run `sight prove web/prove.json` or send the same JSON to `sight_prove`. A dash reads stdin. Rust callers can use `sight::kernel::Job::decode` and `execute`. An unavailable result is a valid response. Decode errors and rejected requests are separate error variants.

## Evidence contract

1. Supply a reference scene with multiple views, image sizes, independent measured scale, observations with standard deviations and a named measurement. Declare numeric `k1` (including zero), its prior, or `"auto"` in every view. Use pixels, metres and degrees. Identify landmark names consistently across frames.
2. Put guesses under `proposals`. Each needs a unique `id` and a `source`. A `length` takes `a`, `b`, `lengthM`, `sigmaM`. A `rightAngle` takes three ordered `points` with the vertex in the middle and `sigmaDeg`. A `pixel` takes `point`, `view`, `xy` and `sigmaPx`. The example holds out p7 in view b.
3. Optionally provide `matches` from an external descriptor model. Each set contains `source`, `view`, `sigmaPx`, an `anchors` map of known landmark names to vectors, and `candidates` with `xy` and `descriptor`. Ambiguous or nonmutual neighbors are skipped. The remaining pixel proposals undergo the same geometric test. No model weights or network service are included.
4. A limit specifies `measure`, `nominalM` and positive `toleranceM`. The reference interval must lie entirely inside the tolerance for `within`, or entirely beyond it for `outside`. An overlap yields `indeterminate`.
5. If the reference scale has a known common multiplicative uncertainty, supply `"scaleBiasBound": 0.01` at the request root for a bound of one percent. The bound must be in [0, 1). For metric measurements Sight divides the endpoints of the random interval by the extreme allowed scale factors and takes the widest resulting interval. A signed rise may cross zero. The reported `twoSigma` still describes only random uncertainty. Decisions use the expanded `interval`. Without a bound, the original interval applies. This adjustment cannot infer a hidden bias or correct a local lens warp.

The reference fit ignores saved warm starts and proposals. Rank loss, poor support, missing lens declarations, inconsistent reference observations and scale supplied solely by catalog bars can produce `unavailable`. The solver projects the reference covariance through each proposed factor and adds observation noise. The witness reports the innovation covariance and Mahalanobis distance in whitened units. A distance over four vetoes the entire factor. Reference residuals are screened at four or at the wider [family-wise gate](verdicts.md#residual-statistics). This is a screening threshold. A pixel factor has two components, so its distance has a different sampling distribution from a scalar residual.

The joint fit anneals the Geman–McClure scale from 32 to 4. Rejected factors retain zero weight. `jointEstimate` is exploratory. Only the held-out reference contributes to `value`, `twoSigma` and the tolerance decision. Reusing a model prediction to generate the reference violates independence. A plausible wrong label, a biased calibration, or a common error in every scale reference may have tiny residuals.

## Audit the browser kernel

From the repository root with Node and Rust installed, run

```sh
rustup target add wasm32-unknown-unknown
cargo build --locked --manifest-path wasm/Cargo.toml --target wasm32-unknown-unknown --release
node web/build.mjs
node web/smoke.mjs
node web/coverage.mjs
```

The builder embeds the binary and fixtures in `web/sight.html`. Open the file for local computation. Camera access requires browser permission and a secure context. The example uses synthetic observations. Paste a real capture request to enable the camera. Freeze, mark each requested landmark and refit. The reticle is a target projection. It does not track the phone or verify that it reached the pose.

The seeded coverage check perturbs 23 image picks at 0.5 px and two scale dimensions at 2 mm, then repeats each trial with both reference dimensions biased high by 1%, with and without the bound, and biased low by 1% with the bound. The synthetic diagonal is √(2.2² + 2.4² + 0.8²) m. Count refusals separately from intervals that miss. A local covariance only describes uncertainty under the supplied model. Check independent dimensions and views before relying on a result.
