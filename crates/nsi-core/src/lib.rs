//! # nsi-core — the locked core of the Neural Substrate Interface
//!
//! NSI is the *narrow waist* for real-time, vendor-agnostic wet-electrophysiology
//! I/O: one typed, time-synchronized acquisition stream plus a symmetric
//! stimulation envelope. This crate defines the **frozen** v0 contract:
//!
//! - [`frame`] — the 64-byte POD [`AcquisitionFrame`] header + zero-copy view.
//! - [`stim`] — the 40-byte POD [`StimulationCommand`] envelope + [`StimAck`].
//! - [`device`] — the [`NeuralDevice`] / [`FrameSink`] traits, [`DeviceDescriptor`],
//!   [`Capabilities`], [`StreamConfig`], and geometry types.
//! - [`clock`] — the [`ClockSource`] hierarchy and uncertainty-quantified [`ClockInfo`].
//! - [`error`] — [`NsiError`] / [`NsiStatus`] / [`Result`].
//! - [`version`] — the `(domain, opset)` [`Version`] tag.
//!
//! ## Invariants
//!
//! - **`std`/`core` only.** No external dependencies in v0.
//! - **Wire types are `#[repr(C)]` POD** with compile-time size assertions
//!   (64-byte frame header, 40-byte stim header).
//! - **The hot path never allocates.** [`FrameSink::on_frame`] receives borrowed,
//!   zero-copy views; producers fill pre-allocated headers.
//!
//! See `SUBSTRATE_SPEC_v0.md` and `spec/` for the normative specification.
//!
//! [`AcquisitionFrame`]: crate::frame::AcquisitionFrame
//! [`StimulationCommand`]: crate::stim::StimulationCommand
//! [`StimAck`]: crate::stim::StimAck
//! [`NeuralDevice`]: crate::device::NeuralDevice
//! [`FrameSink`]: crate::device::FrameSink
//! [`FrameSink::on_frame`]: crate::device::FrameSink::on_frame
//! [`DeviceDescriptor`]: crate::device::DeviceDescriptor
//! [`Capabilities`]: crate::device::Capabilities
//! [`StreamConfig`]: crate::device::StreamConfig
//! [`ClockSource`]: crate::clock::ClockSource
//! [`ClockInfo`]: crate::clock::ClockInfo
//! [`NsiError`]: crate::error::NsiError
//! [`NsiStatus`]: crate::error::NsiStatus
//! [`Result`]: crate::error::Result
//! [`Version`]: crate::version::Version

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod clock;
pub mod device;
pub mod error;
pub mod frame;
pub mod stim;
pub mod version;

// ---------------------------------------------------------------------------
// Curated prelude / flat re-exports for ergonomic downstream use.
// ---------------------------------------------------------------------------

pub use clock::{ClockInfo, ClockSource};
pub use device::{
    Capabilities, DeviceDescriptor, DeviceEvent, Electrode, Features, FrameSink, Geometry,
    NeuralDevice, OverflowPolicy, Position3D, StimCaps, StreamConfig,
};
pub use error::{NsiError, NsiStatus, Result};
pub use frame::{
    AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameFlags, FrameKind, FRAME_HEADER_SIZE,
};
pub use stim::{
    StimAck, StimCmdKind, StimulationCommand, StimulationCommandHeader, TargetMode, TimingMode,
    STIM_HEADER_SIZE,
};
pub use version::{ExtId, Version, CORE_DOMAIN, CORE_OPSET_V0, HEADER_VERSION_V0};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{SYNC_UNCERTAINTY_EXACT, SYNC_UNCERTAINTY_UNKNOWN};

    #[test]
    fn frame_header_is_one_cache_line() {
        assert_eq!(core::mem::size_of::<AcquisitionFrameHeader>(), 64);
        assert_eq!(FRAME_HEADER_SIZE, 64);
    }

    #[test]
    fn stim_header_is_forty_bytes() {
        assert_eq!(core::mem::size_of::<StimulationCommandHeader>(), 40);
        assert_eq!(STIM_HEADER_SIZE, 40);
    }

    #[test]
    fn dtype_sizes_and_roundtrip() {
        for (dt, sz) in [
            (Dtype::I16, 2),
            (Dtype::I32, 4),
            (Dtype::F32, 4),
            (Dtype::U16, 2),
            (Dtype::I8, 1),
        ] {
            assert_eq!(dt.size(), sz);
            assert_eq!(Dtype::from_u8(dt as u8), Some(dt));
        }
        assert_eq!(Dtype::from_u8(5), None);
    }

    #[test]
    fn frame_kind_roundtrip() {
        for fk in [FrameKind::Acquisition, FrameKind::StimAck, FrameKind::StreamMark] {
            assert_eq!(FrameKind::from_u8(fk as u8), Some(fk));
        }
        assert_eq!(FrameKind::from_u8(0x00), None);
        assert_eq!(FrameKind::from_u8(0x02), None);
    }

    #[test]
    fn frame_flag_bit_positions() {
        assert_eq!(FrameFlags::PLANAR.bits(), 0b0000_0001);
        assert_eq!(FrameFlags::GAP_BEFORE.bits(), 0b0000_0100);
        assert_eq!(FrameFlags::SATURATED.bits(), 0b0000_1000);
        assert_eq!(FrameFlags::SYNC_DEGRADED.bits(), 0b0010_0000);
        assert_eq!(FrameFlags::BLANKED.bits(), 0b0100_0000);
    }

    #[test]
    fn frame_flags_round_trip_and_combine() {
        let f = FrameFlags::PLANAR | FrameFlags::SATURATED | FrameFlags::BLANKED;
        assert!(f.contains(FrameFlags::PLANAR));
        assert!(f.contains(FrameFlags::SATURATED));
        assert!(f.contains(FrameFlags::BLANKED));
        assert!(!f.contains(FrameFlags::GAP_BEFORE));
        assert!(f.is_planar());
        assert_eq!(FrameFlags::from_bits(f.bits()), f);

        let mut g = FrameFlags::EMPTY;
        g |= FrameFlags::GAP_BEFORE;
        assert!(g.contains(FrameFlags::GAP_BEFORE));
        assert!(!g.is_planar());
    }

    #[test]
    fn stim_cmd_target_timing_roundtrip() {
        assert_eq!(StimCmdKind::from_u8(0), Some(StimCmdKind::ParametricBiphasic));
        assert_eq!(StimCmdKind::from_u8(1), Some(StimCmdKind::ArbitrarySamples));
        assert_eq!(StimCmdKind::from_u8(2), None);

        for tm in [TargetMode::ChannelBitmap, TargetMode::ChannelList, TargetMode::All] {
            assert_eq!(TargetMode::from_u8(tm as u8), Some(tm));
        }
        for tm in [TimingMode::Immediate, TimingMode::AtDeviceTs, TimingMode::AtTMonoNs] {
            assert_eq!(TimingMode::from_u8(tm as u8), Some(tm));
        }
    }

    #[test]
    fn zeroed_frame_header_defaults() {
        let h = AcquisitionFrameHeader::zeroed();
        assert_eq!(h.header_version, HEADER_VERSION_V0);
        assert_eq!(h.reserved, 0);
        assert_eq!(h.sync_uncertainty_ns, SYNC_UNCERTAINTY_UNKNOWN);
    }

    #[test]
    fn payload_len_matches_dtype_product() {
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = 32;
        h.n_samples = 100;
        assert_eq!(h.payload_len(), Some(32 * 100 * 2));

        h.dtype = 200; // unknown dtype
        assert_eq!(h.payload_len(), None);
    }

    #[test]
    fn frame_view_validates_payload_length() {
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I8 as u8;
        h.n_channels = 4;
        h.n_samples = 3; // expect 12 bytes

        let good = [0u8; 12];
        assert!(AcquisitionFrame::new(&h, &good).is_ok());

        let bad = [0u8; 11];
        assert!(matches!(
            AcquisitionFrame::new(&h, &bad),
            Err(NsiError::InvalidArgument(_))
        ));
    }

    #[test]
    fn sync_uncertainty_sentinels() {
        assert_eq!(SYNC_UNCERTAINTY_EXACT, 0);
        assert_eq!(SYNC_UNCERTAINTY_UNKNOWN, u32::MAX);
    }

    #[test]
    fn version_compatibility() {
        let v0 = Version::CORE_V0;
        assert_eq!(v0, Version::new(0, 0));
        assert!(Version::new(0, 2).is_compatible_with(Version::new(0, 1)));
        assert!(!Version::new(0, 0).is_compatible_with(Version::new(0, 1)));
        assert!(!Version::new(1, 5).is_compatible_with(Version::new(0, 1)));
    }

    #[test]
    fn error_status_lowering() {
        assert_eq!(NsiStatus::Ok as i32, 0);
        assert!(NsiStatus::Ok.is_ok());
        assert_eq!(
            NsiError::Unsupported("stim").status(),
            NsiStatus::Unsupported
        );
        assert_eq!(
            NsiError::VersionMismatch {
                required: Version::new(0, 1),
                offered: Version::new(0, 0),
            }
            .status(),
            NsiStatus::VersionMismatch
        );
        assert_eq!(NsiError::Overflow.status(), NsiStatus::Overflow);
    }

    #[test]
    fn clock_source_ordering_best_first() {
        assert!(ClockSource::HardwareBarcode < ClockSource::Ptp);
        assert!(ClockSource::Ptp < ClockSource::HostNtp);
        assert!(ClockSource::HostNtp < ClockSource::DeviceFree);
        assert_eq!(ClockSource::from_u8(0), Some(ClockSource::HardwareBarcode));
        assert_eq!(ClockSource::from_u8(4), None);
    }

    #[test]
    fn features_bitset() {
        let f = Features::PLANAR_LAYOUT | Features::BACKPRESSURE;
        assert!(f.contains(Features::PLANAR_LAYOUT));
        assert!(f.contains(Features::BACKPRESSURE));
        assert!(!f.contains(Features::HARDWARE_SYNC));
        assert_eq!(Features::from_bits(f.bits()), f);
    }
}
