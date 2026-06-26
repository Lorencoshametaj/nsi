//! # nsi-store — at-rest storage for NSI streams
//!
//! Streaming, constant-memory writers and matching readers for two **real,
//! ecosystem-interoperable** electrophysiology formats, hand-rolled on `std`:
//!
//! - **Zarr v2 store** ([`zarr`]) — a directory of JSON metadata
//!   (`.zgroup`, `.zarray`, `.zattrs`) plus raw little-endian `int16` chunk
//!   files named by chunk coordinate (`0.0`, `1.0`, …). Openable by
//!   `zarr-python` and SpikeInterface's Zarr reader.
//! - **Open Ephys "binary"** ([`openephys`]) — a flat interleaved `int16`
//!   `continuous.dat` plus a `structure.oebin` JSON manifest. Openable by
//!   SpikeInterface's `read_openephys`.
//! - **Raw SpikeGLX / Neuropixels** ([`rawbin`]) — a headerless interleaved
//!   `int16` `.bin` plus a sidecar `.meta` (`key=value` text). The
//!   read-only [`RawBinReader`] replays public SpikeGLX datasets (and any
//!   DANDI/NWB recording exported via SpikeInterface
//!   `recording.save(format="binary")`) with no hardware.
//!
//! Both writers implement [`WriterSink`], a thin wrapper over
//! [`FrameSink`](nsi_core::device::FrameSink): they consume borrowed
//! [`AcquisitionFrame`](nsi_core::frame::AcquisitionFrame)s on the hot path,
//! appending `int16` samples to disk with bounded per-frame memory. Each writer
//! has a matching reader used by `nsi-driver-file` for replay, and each writer's
//! output round-trips through its own reader.
//!
//! ## Conventions
//!
//! - On-disk sample dtype is **`int16` little-endian** for both formats (the NSI
//!   conformance baseline). Non-`i16` source frames are converted on ingest.
//! - Sample layout written to disk is **interleaved / sample-major** (the Zarr
//!   array shape is `[n_samples, n_channels]`; Open Ephys `.dat` is
//!   `[sample0: ch0..chN][sample1: ...]`), matching both ecosystems' defaults.
//!
//! ## Invariants
//!
//! - **std/core only**, no external dependencies.
//! - Writers stream in constant memory; flushing/finalising metadata happens on
//!   [`WriterSink::finish`].

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod json;
pub mod meta;
pub mod openephys;
pub mod rawbin;
pub mod sink;
pub mod zarr;

pub use meta::RecordingMeta;
pub use openephys::{OpenEphysReader, OpenEphysWriter};
pub use rawbin::{RawBinReader, RawGeometry, SpikeGlxMeta};
pub use sink::WriterSink;
pub use zarr::{ZarrReader, ZarrWriter};

use nsi_core::frame::{AcquisitionFrame, Dtype};

/// Extracts one time-row (sample index `s`) of `frame` as interleaved `int16`,
/// writing `n_channels` values into `dst`. Source frames of any dtype/layout
/// are converted; `i32`/`f32`/`u16`/`i8` are saturated/scaled into `i16`.
///
/// This is the single conversion point shared by both writers so the on-disk
/// `int16` semantics are identical across formats.
pub(crate) fn sample_row_to_i16(
    frame: &AcquisitionFrame<'_>,
    s: usize,
    n_channels: usize,
    dst: &mut [i16],
) {
    let h = frame.header();
    let dt = match h.dtype() {
        Some(d) => d,
        None => {
            dst.fill(0);
            return;
        }
    };
    let elem = dt.size();
    let nsm = h.n_samples as usize;
    let planar = h.flags().is_planar();
    let payload = frame.payload();
    for (c, out) in dst.iter_mut().enumerate().take(n_channels) {
        let src_index = if planar { c * nsm + s } else { s * n_channels + c };
        let off = src_index * elem;
        *out = to_i16(&payload[off..off + elem], dt);
    }
}

/// Converts one little-endian sample of `dtype` to `int16`.
fn to_i16(bytes: &[u8], dtype: Dtype) -> i16 {
    match dtype {
        Dtype::I16 => i16::from_le_bytes([bytes[0], bytes[1]]),
        Dtype::U16 => {
            // Centre unsigned midscale (32768) to signed zero.
            (u16::from_le_bytes([bytes[0], bytes[1]]) as i32 - 32768)
                .clamp(i16::MIN as i32, i16::MAX as i32) as i16
        }
        Dtype::I32 => {
            (i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) >> 16) as i16
        }
        Dtype::F32 => {
            let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            (v * i16::MAX as f32).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
        }
        Dtype::I8 => (bytes[0] as i8) as i16,
        _ => 0,
    }
}
