//! The `nsi-bench` binary: run the headline benchmark and print its report.
//!
//! Builds the headline configuration (1024 channels @ 20 kHz, `i16`, 256-sample
//! chunks), drives one benchmark via [`nsi_bench::run`], and prints the
//! formatted [`Report`](nsi_bench::Report) to stdout.
//!
//! The process-global [`CountingAlloc`](nsi_bench::alloc_track::CountingAlloc) is
//! installed as the `#[global_allocator]` here so the harness can prove the
//! consumer thread performs no heap allocation during the steady-state window
//! (see [`nsi_bench::alloc_track`]). Installing it in the binary keeps the
//! instrumentation out of any library link of the crate.

use std::process::ExitCode;

use nsi_bench::alloc_track::CountingAlloc;
use nsi_bench::{run, BenchConfig, Report};

/// Count every heap operation process-wide so the harness can assert the
/// hot-path zero-allocation property empirically.
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() -> ExitCode {
    let cfg = BenchConfig::headline_1024ch_20khz();

    match run(&cfg) {
        Ok(outcome) => {
            println!("{}", Report::new(&outcome));
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("nsi-bench: benchmark failed: {e}");
            ExitCode::FAILURE
        }
    }
}
