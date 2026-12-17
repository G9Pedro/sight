use std::io::Write;
use std::process::ExitCode;

fn main() -> ExitCode {
    match sight::cli::run_typed(std::env::args().skip(1).collect()) {
        Ok(result) => ExitCode::from(result.outcome.code()),
        Err(error) => {
            let _ = writeln!(std::io::stdout().lock(), "{}", error.json());
            ExitCode::FAILURE
        }
    }
}
