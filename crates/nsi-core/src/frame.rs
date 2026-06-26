//! The hot-path acquisition wire format. **⚠ LOCK.**
//!
//! [`AcquisitionFrameHeader`] is a 64-byte, cache-line-sized, `#[repr(C)]` POD
//! header followed immediately by a contiguous payload. This exact layout is
//! the precondition for loaned-message zero-copy: no per-sample parsing, ever.
//!
//! [`AcquisitionFrame`] is a borrowed view (`header` + `payload` slice) handed
//! to a [`FrameSink`](crate::device::FrameSink) on the RT thread. It never owns
//! and never allocates.
//!
//! `sample_rate` is deliberately **not** in the frame — it is a constant of the
//! negotiated [`StreamConfig`](crate::device::StreamConfig), kept off the hot
//! path.

use crate::version::HEADER_VERSION_V0;

/// Size of the POD frame header, in bytes. Exactly one cache line.
pub const FRAME_HEADER_SIZE: usize = 64;

/// Sample data type tag (the `dtype` byte). **⚠ LOCK** — append-only registry.
///
/// `i16` is the default and the conformance baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum Dtype {
    /// 16-bit signed — the default and conformance baseline.
    I16 = 0,
    /// 32-bit signed.
    I32 = 1,
    /// 32-bit IEEE-754 float.
    F32 = 2,
    /// 16-bit unsigned.
    U16 = 3,
    /// 8-bit signed.
    I8 = 4,
}

impl Dtype {
    /// Size of one sample of this dtype, in bytes.
    #[inline]
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            Dtype::I16 | Dtype::U16 => 2,
            Dtype::I32 | Dtype::F32 => 4,
            Dtype::I8 => 1,
        }
    }

    /// Decodes a raw `dtype` byte, returning `None` for unknown values.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Dtype::I16),
            1 => Some(Dtype::I32),
            2 => Some(Dtype::F32),
            3 => Some(Dtype::U16),
            4 => Some(Dtype::I8),
            _ => None,
        }
    }
}

/// Frame-kind tag (the `frame_kind` byte). **⚠ LOCK.**
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum FrameKind {
    /// A timestamped, channel-indexed acquisition frame.
    Acquisition = 0x01,
    /// A stimulation acknowledgement frame.
    StimAck = 0x03,
    /// A stream marker / annotation frame.
    StreamMark = 0x04,
}

impl FrameKind {
    /// Decodes a raw `frame_kind` byte, returning `None` for unknown values.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x01 => Some(FrameKind::Acquisition),
            0x03 => Some(FrameKind::StimAck),
            0x04 => Some(FrameKind::StreamMark),
            _ => None,
        }
    }
}

/// Frame header flag bits (the `flags` byte). **⚠ LOCK.**
///
/// A typed, copyable bitset over the single `flags` byte. Construct from raw
/// bits with [`FrameFlags::from_bits`] and read back with [`FrameFlags::bits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FrameFlags(u8);

impl FrameFlags {
    /// bit0 — payload is planar / channel-major (`[ch0:t0..tN][ch1:..]`)
    /// instead of the default interleaved / sample-major layout.
    pub const PLANAR: FrameFlags = FrameFlags(1 << 0);
    /// bit2 — a sequence gap occurred immediately before this frame
    /// (lost frames; surfaced, never silent).
    pub const GAP_BEFORE: FrameFlags = FrameFlags(1 << 2);
    /// bit3 — one or more samples in this frame saturated the ADC.
    pub const SATURATED: FrameFlags = FrameFlags(1 << 3);
    /// bit5 — the clock mapping for this frame is degraded (uncertainty grew).
    pub const SYNC_DEGRADED: FrameFlags = FrameFlags(1 << 5);
    /// bit6 — the amplifier was blanked (e.g. during stimulation) for part of
    /// this frame; affected samples are not valid neural signal.
    pub const BLANKED: FrameFlags = FrameFlags(1 << 6);

    /// An empty flag set.
    pub const EMPTY: FrameFlags = FrameFlags(0);

    /// Wraps a raw flags byte (unknown/reserved bits are preserved).
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        FrameFlags(bits)
    }

    /// Returns the raw flags byte.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if every bit in `other` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: FrameFlags) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `self` with the bits in `other` set.
    #[inline]
    #[must_use]
    pub const fn with(self, other: FrameFlags) -> Self {
        FrameFlags(self.0 | other.0)
    }

    /// Returns `true` if the payload is planar / channel-major.
    #[inline]
    #[must_use]
    pub const fn is_planar(self) -> bool {
        self.contains(FrameFlags::PLANAR)
    }
}

impl core::ops::BitOr for FrameFlags {
    type Output = FrameFlags;
    #[inline]
    fn bitor(self, rhs: FrameFlags) -> FrameFlags {
        FrameFlags(self.0 | rhs.0)
    }
}

impl core::ops::BitOrAssign for FrameFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: FrameFlags) {
        self.0 |= rhs.0;
    }
}

/// Sentinel for [`AcquisitionFrameHeader::sync_uncertainty_ns`] meaning the
/// uncertainty bound is unknown.
pub const SYNC_UNCERTAINTY_UNKNOWN: u32 = 0xFFFF_FFFF;

/// Sentinel for [`AcquisitionFrameHeader::sync_uncertainty_ns`] meaning exact,
/// same-clock-domain timing (zero uncertainty).
pub const SYNC_UNCERTAINTY_EXACT: u32 = 0;

/// The 64-byte POD acquisition frame header. **⚠ LOCK.**
///
/// Field order and offsets are part of the locked wire contract; do not reorder.
/// The payload follows immediately and contiguously:
/// `payload_len = n_channels * n_samples * dtype.size()`.
///
/// All multi-byte fields are written in the producer's native endianness; the
/// wire contract is same-machine / same-arch in v0 (zero-copy SHM). Cross-arch
/// transport is a runtime concern, not a core-header concern.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AcquisitionFrameHeader {
    /// `frame_kind` — see [`FrameKind`] (`0x01` Acquisition, `0x03` StimAck, `0x04` StreamMark).
    pub frame_kind: u8,
    /// `dtype` — see [`Dtype`].
    pub dtype: u8,
    /// `header_version` — `0` for this spec ([`HEADER_VERSION_V0`]).
    pub header_version: u8,
    /// `flags` — see [`FrameFlags`].
    pub flags: u8,
    /// Clock domain this frame's timestamps belong to.
    pub domain_id: u16,
    /// Number of channels in this frame.
    pub n_channels: u16,
    /// Stable identifier of the opened device.
    pub device_id: u32,
    /// Stable identifier of the opened stream.
    pub stream_id: u32,
    /// Monotonic frame counter (gap detection).
    pub seq: u64,
    /// Samples **per channel** in this frame.
    pub n_samples: u32,
    /// ± bound (ns) mapping `device_clock_ts` to the common base.
    /// `0` = exact same-domain, [`SYNC_UNCERTAINTY_UNKNOWN`] = unknown.
    pub sync_uncertainty_ns: u32,
    /// Raw device clock ticks at sample 0.
    pub device_clock_ts: u64,
    /// Host `CLOCK_MONOTONIC_RAW` ns at ingest; `0` = unset.
    pub host_recv_ts_ns: u64,
    /// Estimated common-timebase ns for sample 0; `0` = not mapped
    /// (consumer must consult [`ClockInfo`](crate::clock::ClockInfo)).
    pub t_mono_ns: u64,
    /// Reserved; must be `0`.
    pub reserved: u64,
}

// ⚠ LOCK: the header is exactly one cache line.
const _: () = assert!(core::mem::size_of::<AcquisitionFrameHeader>() == FRAME_HEADER_SIZE);
const _: () = assert!(core::mem::align_of::<AcquisitionFrameHeader>() <= FRAME_HEADER_SIZE);

impl AcquisitionFrameHeader {
    /// Constructs a zeroed header with `header_version` set to the v0 value.
    ///
    /// All other fields default to `0` / [`FrameKind::Acquisition`] is *not*
    /// implied — set `frame_kind` explicitly before publishing.
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            frame_kind: 0,
            dtype: 0,
            header_version: HEADER_VERSION_V0,
            flags: 0,
            domain_id: 0,
            n_channels: 0,
            device_id: 0,
            stream_id: 0,
            seq: 0,
            n_samples: 0,
            sync_uncertainty_ns: SYNC_UNCERTAINTY_UNKNOWN,
            device_clock_ts: 0,
            host_recv_ts_ns: 0,
            t_mono_ns: 0,
            reserved: 0,
        }
    }

    /// Decoded [`FrameKind`], or `None` if the byte is unknown.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> Option<FrameKind> {
        FrameKind::from_u8(self.frame_kind)
    }

    /// Decoded [`Dtype`], or `None` if the byte is unknown.
    #[inline]
    #[must_use]
    pub const fn dtype(&self) -> Option<Dtype> {
        Dtype::from_u8(self.dtype)
    }

    /// Typed view of the [`FrameFlags`] byte.
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> FrameFlags {
        FrameFlags::from_bits(self.flags)
    }

    /// Expected payload length in bytes for this header, or `None` if the
    /// `dtype` byte is unknown or the product overflows `usize`.
    ///
    /// `payload_len = n_channels * n_samples * dtype.size()`.
    #[inline]
    #[must_use]
    pub fn payload_len(&self) -> Option<usize> {
        let dt = self.dtype()?;
        (self.n_channels as usize)
            .checked_mul(self.n_samples as usize)?
            .checked_mul(dt.size())
    }
}

/// A borrowed, zero-copy view of one acquisition frame: header + contiguous
/// payload. Handed to a [`FrameSink`](crate::device::FrameSink) on the RT
/// thread; valid only for the duration of the call. Never owns, never allocates.
#[derive(Debug, Clone, Copy)]
pub struct AcquisitionFrame<'a> {
    header: &'a AcquisitionFrameHeader,
    payload: &'a [u8],
}

impl<'a> AcquisitionFrame<'a> {
    /// Wraps a header and payload slice into a frame view, validating that the
    /// payload length matches the header (`n_channels * n_samples * dtype`).
    ///
    /// Returns [`NsiError::InvalidArgument`](crate::error::NsiError::InvalidArgument)
    /// on dtype/length mismatch.
    pub fn new(
        header: &'a AcquisitionFrameHeader,
        payload: &'a [u8],
    ) -> crate::error::Result<Self> {
        match header.payload_len() {
            Some(expected) if expected == payload.len() => Ok(Self { header, payload }),
            Some(_) => Err(crate::error::NsiError::InvalidArgument(
                "payload length does not match frame header",
            )),
            None => Err(crate::error::NsiError::InvalidArgument(
                "unknown dtype or payload length overflow",
            )),
        }
    }

    /// Wraps a header and payload slice **without** validating the length.
    ///
    /// For hot-path use where the producer guarantees the invariant. The caller
    /// must ensure `payload.len() == header.payload_len()`.
    #[inline]
    #[must_use]
    pub const fn new_unchecked(header: &'a AcquisitionFrameHeader, payload: &'a [u8]) -> Self {
        Self { header, payload }
    }

    /// The frame header.
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &AcquisitionFrameHeader {
        self.header
    }

    /// The raw, contiguous payload bytes.
    #[inline]
    #[must_use]
    pub const fn payload(&self) -> &[u8] {
        self.payload
    }
}
