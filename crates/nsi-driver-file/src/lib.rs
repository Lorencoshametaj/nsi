//! # nsi-driver-file — replay a recording as a live NSI device
//!
//! [`FileReplayDevice`] is a [`NeuralDevice`](nsi_core::device::NeuralDevice)
//! that streams pre-recorded acquisition frames from disk — a Zarr v2 store, an
//! Open Ephys binary recording, or a raw SpikeGLX / Neuropixels interleaved
//! `int16` `.bin` — back through the standard device contract.
//! It reads `int16` samples via [`nsi_store`]'s readers, packs them into 64-byte
//! [`AcquisitionFrame`](nsi_core::frame::AcquisitionFrame) chunks with a
//! monotonic `seq` and a coherent `device_clock_ts`, and (optionally) paces
//! delivery to wall-clock time at a configurable speed multiplier.
//!
//! Unlike the emulator's synthetic generator, this driver replays *real data*,
//! so the whole stack (DSP, store, closed loop) can be exercised against actual
//! recordings with no hardware.
//!
//! ## Invariants
//!
//! - **std/core only** plus `nsi-core` and `nsi-store`.
//! - Per-chunk emit reuses a pre-allocated header + payload buffer (allocated in
//!   [`open`](nsi_core::device::NeuralDevice::open)); steady-state emit performs
//!   no heap allocation, honouring the [`FrameSink`](nsi_core::device::FrameSink)
//!   contract.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod device;
pub mod source;

pub use device::{FileReplayConfig, FileReplayDevice};
pub use nsi_store::RawGeometry;
pub use source::{RecordingSource, SourceFormat};
