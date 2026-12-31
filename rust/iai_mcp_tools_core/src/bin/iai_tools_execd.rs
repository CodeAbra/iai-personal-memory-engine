use std::process::ExitCode;

use iai_mcp_tools_core::daemon;

fn main() -> ExitCode {
    match daemon::run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("iai_tools_execd failed: {e}");
            ExitCode::FAILURE
        }
    }
}
