//! Channel-major `f32` working buffer decoded from an acquisition chunk.

use nsi_core::error::{NsiError, Result};
use nsi_core::frame::{AcquisitionFrame, Dtype};

/// A reusable, channel-major `f32` scratch buffer for one chunk.
///
/// Layout is always channel-major: sample `s` of channel `c` lives at
/// `data[c * n_samples + s]`, regardless of the source frame's interleaved or
/// planar layout. Sized once via [`ChunkBuffer::with_capacity`] (or grown on
/// first [`load_frame`](ChunkBuffer::load_frame)); steady-state reuse never
/// allocates.
#[derive(Debug, Clone)]
pub struct ChunkBuffer {
    data: Vec<f32>,
    n_channels: usize,
    n_samples: usize,
}

impl ChunkBuffer {
    /// Allocates a buffer sized for `n_channels * n_samples` samples.
    #[must_use]
    pub fn with_capacity(n_channels: usize, n_samples: usize) -> Self {
        Self {
            data: vec![0.0; n_channels * n_samples],
            n_channels,
            n_samples,
        }
    }

    /// Number of channels currently held.
    #[inline]
    #[must_use]
    pub fn n_channels(&self) -> usize {
        self.n_channels
    }

    /// Samples-per-channel currently held.
    #[inline]
    #[must_use]
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// The full channel-major sample buffer (`data[c * n_samples + s]`).
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Mutable access to the full channel-major sample buffer.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Borrows the contiguous samples of channel `ch`.
    #[inline]
    #[must_use]
    pub fn channel(&self, ch: usize) -> &[f32] {
        let base = ch * self.n_samples;
        &self.data[base..base + self.n_samples]
    }

    /// Mutably borrows the contiguous samples of channel `ch`.
    #[inline]
    #[must_use]
    pub fn channel_mut(&mut self, ch: usize) -> &mut [f32] {
        let base = ch * self.n_samples;
        &mut self.data[base..base + self.n_samples]
    }

    /// Decodes `frame` into this buffer as channel-major `f32`, resizing if the
    /// frame's `(n_channels, n_samples)` differs from the current capacity.
    ///
    /// Handles every [`Dtype`] and both interleaved and planar layouts. `i*` /
    /// `u16` samples are converted to `f32` raw counts (not normalised);
    /// downstream stages care only about relative amplitude.
    ///
    /// Returns [`NsiError::InvalidArgument`] if the frame dtype is unknown.
    pub fn load_frame(&mut self, frame: &AcquisitionFrame<'_>) -> Result<()> {
        let h = frame.header();
        let dt = h
            .dtype()
            .ok_or(NsiError::InvalidArgument("unknown dtype"))?;
        let nch = h.n_channels as usize;
        let nsm = h.n_samples as usize;
        let planar = h.flags().is_planar();
        self.resize(nch, nsm);
        decode_into(frame.payload(), dt, nch, nsm, planar, &mut self.data);
        Ok(())
    }

    /// Resizes the buffer to hold `n_channels * n_samples` samples, allocating
    /// only if the new size exceeds the current backing capacity.
    pub fn resize(&mut self, n_channels: usize, n_samples: usize) {
        let needed = n_channels * n_samples;
        if self.data.len() != needed {
            self.data.resize(needed, 0.0);
        }
        self.n_channels = n_channels;
        self.n_samples = n_samples;
    }
}

/// Decodes a typed, interleaved-or-planar payload into a channel-major `f32`
/// destination (`dst[c * n_samples + s]`). `dst` must already be sized to
/// `n_channels * n_samples`.
fn decode_into(
    payload: &[u8],
    dtype: Dtype,
    n_channels: usize,
    n_samples: usize,
    planar: bool,
    dst: &mut [f32],
) {
    let elem = dtype.size();
    for s in 0..n_samples {
        for c in 0..n_channels {
            let src_index = if planar {
                c * n_samples + s
            } else {
                s * n_channels + c
            };
            let off = src_index * elem;
            let value = read_sample(&payload[off..off + elem], dtype);
            dst[c * n_samples + s] = value;
        }
    }
}

/// Decodes one little-endian sample of `dtype` to `f32` raw counts.
#[inline]
fn read_sample(bytes: &[u8], dtype: Dtype) -> f32 {
    match dtype {
        Dtype::I16 => i16::from_le_bytes([bytes[0], bytes[1]]) as f32,
        Dtype::U16 => u16::from_le_bytes([bytes[0], bytes[1]]) as f32,
        Dtype::I32 => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        Dtype::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        Dtype::I8 => (bytes[0] as i8) as f32,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_core::frame::{AcquisitionFrameHeader, FrameFlags, FrameKind};

    fn make_frame_header(nch: u16, nsm: u32, dt: Dtype, planar: bool) -> AcquisitionFrameHeader {
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = dt as u8;
        h.n_channels = nch;
        h.n_samples = nsm;
        h.flags = if planar {
            FrameFlags::PLANAR.bits()
        } else {
            FrameFlags::EMPTY.bits()
        };
        h
    }

    #[test]
    fn decodes_interleaved_i16() {
        // 2 channels, 2 samples interleaved: [c0s0, c1s0, c0s1, c1s1]
        let vals: [i16; 4] = [10, 20, 11, 21];
        let mut payload = Vec::new();
        for v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let h = make_frame_header(2, 2, Dtype::I16, false);
        let frame = AcquisitionFrame::new(&h, &payload).unwrap();
        let mut buf = ChunkBuffer::with_capacity(2, 2);
        buf.load_frame(&frame).unwrap();
        assert_eq!(buf.channel(0), &[10.0, 11.0]);
        assert_eq!(buf.channel(1), &[20.0, 21.0]);
    }

    #[test]
    fn decodes_planar_i16() {
        // 2 channels, 2 samples planar: [c0s0, c0s1, c1s0, c1s1]
        let vals: [i16; 4] = [10, 11, 20, 21];
        let mut payload = Vec::new();
        for v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let h = make_frame_header(2, 2, Dtype::I16, true);
        let frame = AcquisitionFrame::new(&h, &payload).unwrap();
        let mut buf = ChunkBuffer::with_capacity(2, 2);
        buf.load_frame(&frame).unwrap();
        assert_eq!(buf.channel(0), &[10.0, 11.0]);
        assert_eq!(buf.channel(1), &[20.0, 21.0]);
    }
}
