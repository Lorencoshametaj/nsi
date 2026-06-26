//! Payload encoding: normalized `f64` samples → typed bytes in a payload buffer.
//!
//! The synthetic generator produces values in normalized full-scale units; this
//! module scales and clamps them to the negotiated [`Dtype`] and writes them
//! into a contiguous byte buffer in either interleaved (sample-major, default)
//! or planar (channel-major) layout — matching the meaning of
//! [`FrameFlags::PLANAR`](nsi_core::frame::FrameFlags::PLANAR).
//!
//! All writes are little-endian via `to_le_bytes`. v0 is same-arch zero-copy;
//! we pin endianness so replayed fixtures are portable across hosts.

use nsi_core::frame::Dtype;

/// Scales a normalized full-scale value (`-1.0..=1.0`) to one sample of `dtype`
/// and returns its little-endian bytes (length = `dtype.size()`).
///
/// Values outside `[-1.0, 1.0]` are clamped to the dtype's representable range
/// (saturating, never wrapping).
#[must_use]
pub fn encode_sample(value: f64, dtype: Dtype) -> [u8; 4] {
    let v = value.clamp(-1.0, 1.0);
    let mut out = [0u8; 4];
    match dtype {
        Dtype::I16 => {
            let scaled = (v * i16::MAX as f64).round() as i32;
            let s = scaled.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            out[..2].copy_from_slice(&s.to_le_bytes());
        }
        Dtype::U16 => {
            // Map [-1, 1] → [0, u16::MAX], midscale = 32768.
            let unit = (v + 1.0) * 0.5; // [0, 1]
            let scaled = (unit * u16::MAX as f64).round() as i32;
            let s = scaled.clamp(0, u16::MAX as i32) as u16;
            out[..2].copy_from_slice(&s.to_le_bytes());
        }
        Dtype::I32 => {
            let scaled = (v * i32::MAX as f64).round();
            let s = scaled.clamp(i32::MIN as f64, i32::MAX as f64) as i32;
            out.copy_from_slice(&s.to_le_bytes());
        }
        Dtype::F32 => {
            out.copy_from_slice(&(v as f32).to_le_bytes());
        }
        Dtype::I8 => {
            let scaled = (v * i8::MAX as f64).round() as i32;
            let s = scaled.clamp(i8::MIN as i32, i8::MAX as i32) as i8;
            out[..1].copy_from_slice(&s.to_le_bytes());
        }
        // `Dtype` is `#[non_exhaustive]`; future dtypes encode as zero until
        // this codec learns them. Producers only emit dtypes they advertise.
        _ => {}
    }
    out
}

/// Whether a payload buffer is laid out planar (channel-major) or interleaved
/// (sample-major, the NSI default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// `[ch0:s0, ch1:s0, ..., chN:s0, ch0:s1, ...]` — the default.
    Interleaved,
    /// `[ch0:s0..sM, ch1:s0..sM, ...]` — requires `FrameFlags::PLANAR`.
    Planar,
}

impl Layout {
    /// Byte offset of `(channel, sample)` within a payload buffer of
    /// `n_channels * n_samples * dtype.size()` bytes.
    #[inline]
    #[must_use]
    pub fn byte_offset(
        self,
        channel: usize,
        sample: usize,
        n_channels: usize,
        n_samples: usize,
        elem_size: usize,
    ) -> usize {
        let elem_index = match self {
            Layout::Interleaved => sample * n_channels + channel,
            Layout::Planar => channel * n_samples + sample,
        };
        elem_index * elem_size
    }
}
