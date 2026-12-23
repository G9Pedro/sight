# Porting Sight to Blood

The Rust tree at `7a8b8e6` (still beside this directory) is the reference. The Blood tree in
`blood/` must do the same work and give the same answers. The Rust source goes away once the two
agree.

## Rules

1. **Complete.** Port every behaviour, option, error and limit of your modules. Leave no stub and
   no "later". If something you need belongs to an unported module, define the piece you need in
   *that* module's namespace and file only when the brief gives it to you; otherwise say so in
   your report.
2. **Same numbers.** Code made of `+ - * / sqrt`, comparisons and integers must match Rust bit for
   bit: keep the order of operations and the starting value of every sum (`Iterator::sum` for
   floats starts at `-0.0`). Code that calls `sin cos tan atan2 exp ln pow hypot cbrt` goes
   through Blood's own math library, so compare it within a tolerance you state in the test.
3. **Prove it.** Write `oracle/NAME.rs`, which runs the Rust release on fixed inputs and prints
   digests or values. Run it with `./oracle.sh NAME`, and assert what it printed in
   `src/NAME_tests.blood`. Never assert a value that the Blood code produced. Port the module's
   Rust `#[test]`s too, unless an oracle digest covers the same thing.
4. **Write Blood, not transliterated Rust.** Small functions, plain names, one way to do a thing.
   Drop wrappers that only satisfied the borrow checker, duplicated helpers, and SIMD intrinsics
   whose scalar form gives the same bits. Use `std.simd` only for hot loops that you measured.
   Comments say what the code cannot: `///` for a public item, nothing that restates the line.
5. **Faster than Rust.** Every command and hot path must beat the Rust release, on one thread and on
   several, without changing the answer. Compare release builds on the same input, alternating the
   two, at least five runs each, and report the best wall and CPU time of both. When a gap remains,
   profile it and improve the algorithm, the memory layout, allocation, parallelism or `std.simd`.
   Blood compiles for x86-64-v3, so AVX2 needs no run-time check. The VPS is often overloaded:
   take `flock ~/dev/sight-blood/bench.lock` around a measurement, trust CPU time over wall time,
   and run everything there under `nice -n 15`.
6. **Blood's libraries first.** Before writing or tuning a general routine, look in `std` and in
   Blood's packages (`~/dev/sight-blood/blood-src/pkg`, README.md there lists them): `pkg/image`
   (PNG, JPEG, resampling; PNG decodes 3x faster than libpng), `std.compress` (deflate, zlib),
   `std.json` (`std.json.Doc`, about as fast as yyjson), `pkg/math`, `pkg/blas`. Replace our own
   code when theirs gives the same answer and is faster. A PNG or zlib stream may differ in its
   bytes if it decodes to the same pixels and is no more than 5% larger; a JPEG may not, unless
   every sample is the same.
7. **Own your files.** Edit only the files in your brief. If a shared file (`json*`, `linalg*`,
   `geom*`, `image*`, `scheduler*`, `fmt*`, `error*`, `package.blood`) has a bug or lacks a small
   general helper, make the smallest change, commit it alone, and mention it in your report.

## Workflow

- `./sync.sh NAME "blood check 2>&1 | head -60" src/mine.blood src/mine` builds the last commit
  plus the files you list, in your own directory on the VPS. Use your module's name for `NAME`,
  and always list your files, so that nobody's unfinished work breaks your build.
- `./sync.sh NAME "blood test 'sight.mine.*' 2>&1 | tail -30" FILES`. See `blood test --help`
  for filters. Keep each command under two minutes; pass long ones through `timeout`.
- Commit when your files check and pass:
  `git add FILES && git commit -m "..." -- FILES`. Several authors share this worktree and its
  index: never use `git add -A`, `commit -a`, `stash`, `reset`, `checkout` or `rebase`, never
  touch another author's files, and retry when `index.lock` is held. Do not push.
  End messages with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.
- Nothing heavy runs on the Windows PC. On the VPS stay under `~/dev/sight-blood`; never touch
  Docker or `/opt`. Use at most four threads for a long run, and remove large scratch files.
- Blood's own source is at `~/dev/sight-blood/blood-src` on the VPS (`ssh vps-dev`). Grep `std/`
  for a function before you write one. Guides: `docs/guide/*.md`,
  `skills/blood/references/{language,traps,errors}.md`. `blood explain CODE` explains an error.

## Layout

`src/a/b.rs` becomes `src/a/b.blood`. Files of one Rust module share its namespace: everything
under `src/video/` that callers see is `sight.video`; give a subsystem its own namespace
(`sight.video.hevc`) when it has many private names. Names stay the same as in Rust where they
are good, so that callers in unported modules can guess them: `crate::geom::mul3` is
`sight.geom.mul3`, and a method `x.f()` is `pub fn Type.f(x: Type)`.

## What is already here

| Rust | Blood |
| --- | --- |
| `crate::Error`, `Result<T>` | `fails { sight.Error }`, constructors in `src/error.blood` |
| `V2 V3 M3` | `[f64; 2] [f64; 3] [f64; 9]` (Blood has no plain type alias) |
| `crate::geom::*` | `sight.geom` (`geom.blood`, `geom/camera.blood`, `geom/projection.blood`). The `frames.rs` newtypes are gone: `c.project_visible(x)`, `to_camera(r, t, x)`, `normalized_ray(p, near)`; `geom::Rng` is `sight.geom.Rng`; closures go last: `lm_small(start, iters, \|p\| ..)`, `nelder_mead(start, steps, iters, tol, \|p\| ..)` |
| `crate::linalg::*` | `sight.linalg`, `.landmark`, `.schur`, `.sparse` |
| `crate::image::*` | `sight.image` (file reading and writing arrive with the codecs) |
| `format!("{x}")`, `{x:?}`, `{x:.3}` on floats | `sight.fmt.display`, `.debug`, `.fixed`: the same text as Rust |
| `crate::json::{Value, Map}`, `json!` | `sight.json` (`json.blood`): `Map.new()`, `m.put("k", v)`, `v.get("k")`, `v.pointer("/a/b")` |
| `json::record!`, `strings!` | `@derive(sight.json.Encode, sight.json.Decode)`, below |
| `HashMap`/`BTreeMap`/`IndexMap` | `std.Map` / `std.BTreeMap` / `std.OrderedMap`; never let the order of a `std.Map` reach an answer |
| rayon, `crate::scheduler` | `sight.scheduler`: `map(n, f)`, `map_min`, `map_dynamic`, `map_spans` (per-lane scratch), `chunks_mut`, `sum`, `first_failure`, `concat` |

Anything parallel says `needs { sight.Par }`. Tests provide it:
`provide { std.tasks.PoolTasks, sight.scheduler.Lanes.Of(4) } { .. }`.

Records:

```blood
@derive(sight.json.Encode, sight.json.Decode)
@sight.json.Encode(strict: true)                       // record!(strict ..): refuse unknown keys
pub struct Shot {
    f: f64,                                             // f: "f" field always
    @sight.json.Encode(key: "hfov_deg") hfov: f64,      // another wire key
    @sight.json.Encode(optional: true) k1: f64,         // optional always
    @sight.json.Encode(optional: true, omit: true) note: Option<str>, // optional some | nonempty
    @sight.json.Encode(alias: "pts") points: Vec<[f64; 2]>,           // alias
    @sight.json.Encode(skip: true) scratch: u64,        // @skip
}
```

A fieldless enum travels as its snake_case name; `@sight.json.Encode(key: "..")` on a variant
overrides it. Attributes always name `Encode`, also for decoding.

## Blood in one page

- `namespace a.b` opens a file. There are no imports: always write full paths
  (`sight.linalg.sym_eig`); names of your own namespace and its parents need no prefix.
- `let` is mutable and there is no `mut` binding. Parameters are read borrows unless `mut x: T` or
  `move x: T`; repeat it at the call, `f(mut x, move y)`. A method receiver needs nothing.
- No `as`: `.to_f64()`, `.to_u64()`, `.to_i32()`; float to integer saturates like Rust. Indexes and
  lengths are `u64`. Integer arithmetic traps on overflow: `wrapping_mul`, or
  `@overflow(wrap)` on a function. A shift count has the type of the shifted value.
- `-> T fails { E }`, `fail e`, `f()?`, `f() ?? default`, `try { .. } catch { e => .. }`,
  `(try f()).ok()`. `if x is .Some(v) { }`, `let .Some(v) = x else { return .. }`.
- No slice patterns in `let`: `let (a, b) = (v[0], v[1])`. Slices: `a[i..]`, `a[i..j]`.
- Annotate literals that infer nothing: `let x: f64 = 0.0`, `let v: Vec<f64> = []`,
  `Vec.filled(n, 0.0f64)`. A `match` that yields `.Some(..)` needs its type on the `let`.
- `[T]` is a view, `Vec<T>` owns; return `Vec<T>`. `Vec.append_copy` takes a `Vec`; push a slice
  with a loop (`push_bytes` for bytes).
- `@derive(Copy)` for small plain values. Everything else moves; `.clone()` works on any type
  without a derive. `Eq Ord Hash Show Default` derive.
- A function that returns a view of a parameter says `from { v }`; a trait function that returns
  an owned value says `from {}`. When a returned view is refused, use recursion or a small helper
  that returns from one place. `s[a..b].clone()` owns a piece of text.
- You cannot mutate through a `match` payload: use `std.mem.take`/`replace`, or index a `Vec`.
- Closures exist only as call arguments: never stored in a `let`, a field or a `Vec`. A closure
  that is a parameter can be passed on, but cannot be captured by another closure given to a
  parallel map. Choose behaviour with an `enum` and `match`.
- Parallel closures read what they capture; write through `chunks_mut`, or return values.
- `std.BTreeMap` has no `for` loop: `m.for_each(|k, v| ..)`.
- `std.f64.min/max` ignore NaN like Rust's; `std.num.min/max/clamp` serve integers.
- Tests: `test "a sentence that states the fact" { assert .. }` in `*_tests.blood`.
- One file that does not parse blocks every other file's check.
- Files and environment are services: grep `std.sys.Fs`, `std.sys.Env.var`, and list them in
  `needs { .. }`.
- C libraries: `extern service` plus `ffi` in `package.blood` (`docs/guide/ffi.md`). When Blood
  lacks a whole library, make it a package under `blood/pkg/NAME`.

## Traps earlier authors hit

- `sight.geom.RAD` is 180/π. Rust's `x.to_radians()` is `x * (std.f64.PI / 180.0)`.
- Numbers in text go through `sight.fmt` (`display` = `{x}`, `debug` = `{x:?}`, `fixed` =
  `{x:.n}`), which matches Rust. Blood's own shortest digits differ on exact ties.
- `priv` hides a name outside its file, but names must still be unique across every file of a
  namespace, tests included.
- `needs { .. }` comes before `fails { .. }`. `assert` takes no message. `test` is a keyword.
- No integer `!` (write `x ^ MAX`), byte literals, `+|`, or compile-time file embedding. Bytes of a
  text: `std.bytes.of_str(s)`. `is` does not match tuples. `@derive(Default)` refuses array fields.
- Bind the result of `try` before you call a method on it. `match try { f()? } { .Ok(v) => ..,
  .Err(e) => .. }` works. `.to_owned()` exists only on views.
- A mutable subslice goes straight into the call: `f(mut x[a..b])`.
- A view of a local cannot reach a returned tuple, even through a helper that returns an owned
  `str`. Build a fresh value instead.
- An `@overflow(wrap)` function cannot give a closure to a generic std function.
- A parallel closure can use a service only if the service is `shareable`.
- `blood check` passes things that `blood test` and `blood build` reject. Run all three once.
- A `.blood` file anywhere in the tree is loaded. When you use `sync.sh` with a file list, list new
  directories and test data too.
- Tests use `std.sys.MemFs`; each needs its own scratch directory. Only the real `main` provides host
  services. For a large dump, write a temporary `main` in your VPS copy.
- `blood test -k TEXT` narrows by name. Give long tests `--timeout` and `--release`.
- A literal `$` in text is `$$`. `push_f64_sci` rounds ties up (Rust: to even), 18 digits at most.
- `f64` has no `.powf`: use `std.f64.pow`. A `()` function that ends in a call with a value needs
  `let _ =`. `Vec.insert` can fail. `std.Map.get_view` gives a view.
- Blood has no mutable statics, so a wasm export cannot keep a buffer between calls.
