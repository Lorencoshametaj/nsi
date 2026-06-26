//! # nsi-bench — the NSI std-only benchmark harness
//!
//! `nsi-bench` measures the steady-state cost of the NSI hot path. It wires a
//! synthetic acquisition source (an emulator [`NeuralDevice`]) through a
//! runtime pipeline (a bounded, lock-light SPSC hand-off) into a stub at-rest
//! writer modelled on NWB/Zarr, then reports:
//!
//! - **Sustained throughput** — frames/s and MB/s, extrapolated to GB/h.
//! - **Per-frame jitter** — p50 / p99 / p99.9 of the inter-frame delivery
//!   interval and of the per-frame sink service time.
//! - **Hot-path allocations** — exact allocation/free counts on the RT thread,
//!   via a process-global counting allocator ([`alloc_track`]).
//!
//! ## Topology
//!
//! ```text
//!   emu::EmuDevice  --on_frame(borrowed)-->  runtime::Pipeline  -->  writer::StubWriter
//!     (NeuralDevice)        (FrameSink)         (SPSC ring)            (NWB/Zarr stub)
//! ```
//!
//! Everything is `std`/`core` only — no `tokio`, no `crossbeam`, no
//! `criterion`. The SPSC ring, the percentile histogram, and the allocation
//! counter are all implemented in-crate.
//!
//! ## Why the sibling crates are vendored here (for now)
//!
//! The canonical design splits this into `nsi-driver-emu` (the device) and
//! `nsi-runtime` (the pipeline). Those crates have not landed yet, so the
//! [`emu`] and [`runtime`] modules implement the same behaviour against the
//! locked [`nsi_core`] trait surface. When the crates land, this crate depends
//! on them by path and these modules become thin re-exports.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod alloc_track;
pub mod clock_src;
pub mod config;
pub mod emu;
pub mod harness;
pub mod report;
pub mod runtime;
pub mod stats;
pub mod writer;

pub use config::BenchConfig;
pub use harness::{run, BenchOutcome};
pub use report::Report;
pub use stats::{Histogram, Percentiles};
