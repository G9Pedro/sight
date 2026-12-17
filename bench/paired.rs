//! Standalone timing driver. Build with rustc --edition 2021 -O bench/paired.rs.
//! Usage: paired OLD NEW FRESH_DIR JOBS BLOCKS --input PACKET [auto options]
use std::{
    env, fs, io,
    path::PathBuf,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

fn positive(s: Option<std::ffi::OsString>) -> Result<usize, &'static str> {
    s.and_then(|x| x.to_str()?.parse().ok()).filter(|&n| n > 0).ok_or("expected a positive integer")
}

fn measure(cmd: &mut Command) -> io::Result<f64> {
    let start = Instant::now();
    let mut child = cmd.spawn()?;
    loop {
        if let Some(status) = child.try_wait()? {
            let elapsed = start.elapsed();
            if !status.success() {
                return Err(io::Error::other(format!("sight auto failed with {status}")));
            }
            return Ok(elapsed.as_secs_f64());
        }
        if start.elapsed() >= Duration::from_secs(1800) {
            let _ = child.kill();
            child.wait()?;
            return Err(io::Error::new(io::ErrorKind::TimedOut, "sight auto exceeded 30 minutes"));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let usage = "paired OLD NEW FRESH_DIR JOBS BLOCKS --input PACKET [auto options]";
    let old = fs::canonicalize(args.next().ok_or(usage)?)?;
    let new = fs::canonicalize(args.next().ok_or(usage)?)?;
    let root = PathBuf::from(args.next().ok_or(usage)?);
    let jobs = positive(args.next())?.to_string();
    let blocks = positive(args.next())?;
    let options: Vec<_> = args.collect();
    if old == new
        || options.is_empty()
        || options.iter().any(|a| {
            let key = a.to_string_lossy();
            matches!(key.split('=').next(), Some("--out" | "--device"))
        })
    {
        return Err(usage.into());
    }
    fs::create_dir(&root)?;
    let root = root.canonicalize()?;
    let empty = root.join("no-tools");
    fs::create_dir(&empty)?;
    for trial in 0..blocks.checked_mul(4).ok_or("too many blocks")? {
        let side = [0, 1, 1, 0][trial % 4];
        let out = root.join(trial.to_string());
        let mut cmd = Command::new([&old, &new][side]);
        cmd.arg("auto")
            .args(&options)
            .args(["--device", "cpu"])
            .arg("--out")
            .arg(&out)
            .env("RAYON_NUM_THREADS", &jobs)
            .env("SIGHT_THREADS", &jobs)
            .stdout(Stdio::from(fs::File::create(root.join(format!("{trial}.log")))?));
        if side == 1 {
            cmd.env("PATH", &empty);
        }
        let seconds = measure(&mut cmd)?;
        if !out.join("result.json").is_file() {
            return Err("missing result.json".into());
        }
        println!(r#"{{"trial":{trial},"side":{side},"seconds":{seconds}}}"#);
    }
    Ok(())
}
