//! The `nsid` binary entry point: parse args and dispatch into the library.

use std::io::Write;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    let code = nsi_cli::run(&argv, &mut lock);
    let _ = lock.flush();
    std::process::exit(code);
}
