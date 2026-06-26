//! # nsi-driver-emu — zero-hardware NSI drivers
//!
//! The **first** drivers for the Neural Substrate Interface: software
//! implementations of [`NeuralDevice`] that emit valid 64-byte
//! [`AcquisitionFrame`]s with no physical hardware attached. They are what let
//! the rest of the stack — runtime, conformance suite, benchmarks — be built
//! and tested end-to-end.
//!
//! Two drivers are provided:
//!
//! - [`SyntheticDevice`] ([`synthetic`]) — a parametric signal generator.
//!   Configurable `n_channels`, `sample_rate`, `dtype`, and waveform; emits a
//!   monotonic `seq`, a coherent `device_clock_ts`, and a deterministic
//!   sine/noise payload. The reference producer for conformance and load tests.
//! - [`ReplayDevice`] ([`replay`]) — a file/DANDI replay **stub** that streams
//!   pre-recorded frames from disk. The signatures and module structure are
//!   complete; the decode/IO bodies are deferred (`todo!()`).
//!
//! ## Design notes
//!
//! - **std/core only**, no external dependencies, matching the core invariant.
//! - The generators own a pre-allocated header + payload scratch buffer and
//!   reuse it every chunk, so the steady-state emit path performs no heap
//!   allocation — honouring the [`FrameSink`] hot-path contract.
//! - All wire types come from [`nsi_core`]; this crate **never** redefines them.
//!
//! [`AcquisitionFrame`]: nsi_core::frame::AcquisitionFrame
//! [`NeuralDevice`]: nsi_core::device::NeuralDevice
//! [`FrameSink`]: nsi_core::device::FrameSink

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod codec;
pub mod replay;
pub mod synthetic;
pub mod waveform;

pub use replay::{ReplayConfig, ReplayDevice, ReplaySource};
pub use synthetic::{SyntheticConfig, SyntheticDevice};
pub use waveform::{Waveform, WaveformParams};
