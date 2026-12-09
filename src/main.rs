fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = sight::cli::run(argv) {
        println!("{}", serde_json::json!({ "ok": false, "error": e }));
        std::process::exit(1);
    }
}
