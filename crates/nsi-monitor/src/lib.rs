//! # nsi-monitor — the live monitoring layer for NSI
//!
//! A zero-dependency (std/core only) monitoring layer that taps a live NSI
//! acquisition + DSP pipeline and serves a self-contained, no-internet dashboard
//! over a hand-rolled HTTP/1.1 + Server-Sent-Events server.
//!
//! ## Pieces
//!
//! - [`state`] — [`MonitorState`]: bounded, rolling aggregation of everything
//!   the dashboard renders (per-channel decimated waveforms, a spike-event ring
//!   for the raster, per-channel firing rates, throughput, per-frame delivery
//!   jitter percentiles, sorted-unit count, closed-loop stim count). It is a
//!   plain owned snapshot; the [`sink`] keeps the *live* version behind cheap
//!   atomics + a small mutex.
//! - [`sink`] — [`MonitorSink`]: a [`FrameSink`](nsi_core::FrameSink) that runs
//!   the DSP pipeline on each frame, then taps the result **cheaply and without
//!   blocking the hot path** (atomics for counters; `try_lock` to fold a
//!   decimated waveform + spikes into the rolling state, dropping the update
//!   rather than blocking if the snapshot is being read).
//! - [`server`] — a hand-rolled HTTP/1.1 server: `GET /` returns the
//!   self-contained dashboard, `GET /events` streams a JSON [`MonitorState`]
//!   snapshot as Server-Sent-Events at a fixed cadence. Clean shutdown via a
//!   stop flag.
//! - [`dashboard`] — the inline HTML/CSS/JS dashboard (no external resources).
//!
//! ## Invariants
//!
//! - **std/core only.** The HTTP server, SSE framing, and JSON are hand-rolled;
//!   JSON values reuse [`nsi_store::json`].
//! - **The hot path never blocks.** [`MonitorSink::on_frame`] copies only small,
//!   decimated data and uses `try_lock`; a contended snapshot is skipped, never
//!   waited on.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod dashboard;
pub mod server;
pub mod sink;
pub mod state;

pub use server::{MonitorServer, ServerConfig};
pub use sink::{MonitorSink, MonitorSinkConfig};
pub use state::{MonitorState, RasterSpike, WaveformTrace};
