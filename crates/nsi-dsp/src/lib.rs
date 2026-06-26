//! # nsi-dsp — real-time DSP over NSI acquisition chunks
//!
//! A small, allocation-free (after init) DSP pipeline operating on the
//! channel-major `f32` working buffers decoded from
//! [`AcquisitionFrame`](nsi_core::frame::AcquisitionFrame) chunks. Every stage
//! keeps **per-channel state** so it can be driven incrementally, one chunk at
//! a time, exactly as a real-time runtime delivers them.
//!
//! ## Stages
//!
//! - [`Biquad`] / [`BandpassFilter`] — a Direct-Form-II-Transposed biquad with
//!   per-channel state, plus an RBJ bandpass coefficient designer.
//! - [`CommonAverageReference`] — per-sample common-*median* reference (CMR):
//!   subtracts the robust cross-channel median from every channel. (The median,
//!   unlike the mean, is immune to a single channel's large spike leaking onto
//!   the others — see `car.rs`.)
//! - [`SpikeDetector`] — per-channel MAD/std threshold detector with a
//!   refractory period; emits [`SpikeEvent`]s carrying channel, sample index,
//!   timestamp, and peak amplitude.
//! - [`Pipeline`] — the canonical wiring: decode → bandpass → CAR → detect.
//!
//! ## Data model
//!
//! NSI payloads are typed bytes (interleaved or planar). To do real arithmetic
//! we decode a chunk into a [`ChunkBuffer`]: a reusable, channel-major `f32`
//! scratch (`buf[ch * n_samples + s]`). [`ChunkBuffer::load_frame`] fills it
//! from any [`AcquisitionFrame`] regardless of dtype/layout. All stages operate
//! in place on this buffer; nothing allocates per chunk once sized.
//!
//! ## Invariants
//!
//! - **std/core only**, no external dependencies.
//! - **No allocation on the per-chunk path** once buffers are sized for the
//!   stream's `(n_channels, chunk_samples)`.
//!
//! [`AcquisitionFrame`]: nsi_core::frame::AcquisitionFrame

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod buffer;
pub mod car;
pub mod detect;
pub mod filter;
pub mod pipeline;

pub use buffer::ChunkBuffer;
pub use car::CommonAverageReference;
pub use detect::{Feature, SpikeDetector, SpikeDetectorConfig, SpikeEvent, ThresholdMode};
pub use filter::{BandpassFilter, Biquad, BiquadCoeffs};
pub use pipeline::{Pipeline, PipelineConfig};
