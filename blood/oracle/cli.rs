// The failures and answers of the command line, as the Rust release reports them.
fn show(argv: &[&str]) {
    let argv: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
    println!("== {}", argv.join(" "));
    match sight::cli::run_typed(argv) {
        Ok(done) => println!("code {}", done.outcome.code()),
        Err(error) => println!("{}\ncode 1", error.json()),
    }
}

fn main() {
    std::env::set_current_dir(std::env::temp_dir()).unwrap();
    show(&["doctor", "--strict"]);
    show(&["qqqqqqqqqq"]);
    show(&["pick", "no-such-scene.json", "p@a=1,2"]);
    show(&["import", "no-such-points.json", "no-such-dst.json"]);
    show(&["gpu-bench", "--device", "cpu"]);
    show(&["priors", "--device", "quantum"]);
    show(&["gpu-bench", "--n", "many", "--device", "cpu"]);
    show(&["motion"]);
    show(&["init"]);
}
