//! # nsi-cli — library backing the `nsid` command-line tool
//!
//! The CLI logic lives here (testable, no `main`); `src/main.rs` is a thin
//! wrapper that parses `std::env::args` and dispatches into [`run`].
//!
//! ## Command topology
//!
//! ```text
//! nsid record  --device <emu|file> [--input <path>] --out <dir>
//!              [--format <zarr|openephys>] [--channels N] [--rate HZ]
//!              [--chunk N] [--frames N] [--speed X]
//! nsid replay  --input <dir> [--format <zarr|openephys>] [--speed X] [--loop]
//! nsid process --input <dir> [--low HZ] [--high HZ] [--car] [--k F]
//! nsid loop    --input <dir> [--low HZ] [--high HZ] [--amp uA] [--every|--channel C]
//! nsid info    --input <dir>
//! ```
//!
//! Every subcommand wires the real NSI crates end-to-end: emulator/file device →
//! (DSP) → store/closed-loop, using only `std`.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod args;
pub mod cmd;

pub use args::{Args, Command};

use std::io::Write;

/// Runs `nsid` with the given argument list (excluding the program name),
/// writing human-readable output to `out`. Returns the process exit code.
pub fn run(argv: &[String], out: &mut dyn Write) -> i32 {
    let args = match Args::parse(argv) {
        Ok(a) => a,
        Err(msg) => {
            let _ = writeln!(out, "error: {msg}");
            let _ = writeln!(out, "{}", args::USAGE);
            return 2;
        }
    };
    let result = match args.command {
        Command::Help => {
            let _ = writeln!(out, "{}", args::USAGE);
            Ok(())
        }
        Command::Run(c) => cmd::run::run(&c, out),
        Command::Demo(c) => cmd::demo::run(&c, out),
        Command::Record(c) => cmd::record::run(&c, out),
        Command::Replay(c) => cmd::replay::run(&c, out),
        Command::Process(c) => cmd::process::run(&c, out),
        Command::Sort(c) => cmd::sort::run(&c, out),
        Command::Loop(c) => cmd::loop_cmd::run(&c, out),
        Command::Info(c) => cmd::info::run(&c, out),
        Command::Monitor(c) => cmd::monitor::run(&c, out),
        Command::IntanSelftest(c) => cmd::intan_selftest::run(&c, out),
    };
    match result {
        Ok(()) => 0,
        Err(e) => {
            let _ = writeln!(out, "error: {e}");
            1
        }
    }
}
