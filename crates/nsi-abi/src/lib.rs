//! # nsi-abi — the stable C ABI for NSI drivers
//!
//! This crate is the **binary contract** between an NSI host and a vendor
//! driver shipped as a dynamic library. Where [`nsi_core`] defines the
//! idiomatic Rust traits and wire types, `nsi-abi` defines their `#[repr(C)]`
//! projection:
//!
//! - [`vtable`] — the [`NsiDriverVTable`] (a `#[repr(C)]` table of
//!   `extern "C"` function pointers mirroring [`nsi_core::device::NeuralDevice`]),
//!   the [`NSI_ABI_V0`] version constant, and the
//!   [`nsi_driver_entry_v0`](vtable::nsi_driver_entry_v0) entry-point shape.
//! - [`mirror`] — `#[repr(C)]` mirror structs for the descriptor, capabilities,
//!   clock model, stream config, and stim ack (the rich core types use
//!   `String`/`Vec`/`Option`, which have no stable C layout).
//! - [`status`] — re-export of the `#[repr(i32)]`
//!   [`NsiStatus`](nsi_core::error::NsiStatus) carried across the boundary.
//! - [`marshal`] — copies between mirror structs and owned core types, run once
//!   at negotiation, never on the hot path.
//! - [`convert`] — status ⇄ [`NsiError`](nsi_core::error::NsiError) mapping.
//! - [`wrapper`] — [`VTableDevice`](wrapper::VTableDevice), a **safe** adapter
//!   that presents a loaded vtable as a `dyn NeuralDevice`.
//!
//! ## ABI rules
//!
//! - **Wire/ABI types are `#[repr(C)]`** with no `String`/`Vec`/`Option` fields;
//!   variable-length data is carried as `(ptr, len)` spans owned by the
//!   producer.
//! - **The hot path never crosses a vtable call.** Acquisition rides the
//!   [`NsiFrameCallbacks`](vtable::NsiFrameCallbacks) table installed at `start`.
//! - **`std`/`core` + `nsi-core` only.** No external dependencies in v0.
//! - All boundary functions are `unsafe extern "C"`; [`wrapper`] upholds their
//!   contracts so safe callers never write `unsafe`.
//!
//! ## C header generation
//!
//! A `cbindgen` configuration would emit `nsi_abi.h` from these `#[repr(C)]`
//! types. To honour the v0 zero-dependency invariant, `cbindgen` is **not** a
//! build dependency; see `build.rs` for the documented opt-in stub.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod convert;
pub mod marshal;
pub mod mirror;
pub mod status;
pub mod vtable;
pub mod wrapper;

// ---------------------------------------------------------------------------
// Curated flat re-exports.
// ---------------------------------------------------------------------------

pub use status::NsiStatus;
pub use vtable::{
    NsiDeviceEvent, NsiDriverEntryFn, NsiDriverVTable, NsiEventKind, NsiFrameCallbacks,
    nsi_driver_entry_v0, NSI_ABI_V0, NSI_DRIVER_ENTRY_SYMBOL,
};
pub use wrapper::VTableDevice;

// Re-export the core crate so downstream FFI authors get one consistent set of
// types without an explicit `nsi-core` dependency.
pub use nsi_core;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mirror::{NsiClockInfo, NsiStimAck, NsiVersion};
    use nsi_core::clock::{ClockInfo, ClockSource};
    use nsi_core::stim::StimAck;
    use nsi_core::version::Version;

    #[test]
    fn abi_version_is_zero() {
        assert_eq!(NSI_ABI_V0, 0);
        assert_eq!(NSI_DRIVER_ENTRY_SYMBOL, "nsi_driver_entry_v0");
    }

    #[test]
    fn status_round_trips_through_raw() {
        for st in [
            NsiStatus::Ok,
            NsiStatus::Error,
            NsiStatus::InvalidArgument,
            NsiStatus::Unsupported,
            NsiStatus::InvalidState,
            NsiStatus::VersionMismatch,
            NsiStatus::ConfigRejected,
            NsiStatus::Overflow,
            NsiStatus::Timeout,
            NsiStatus::Io,
        ] {
            assert_eq!(status::status_from_raw(status::status_to_raw(st)), st);
        }
        // Unknown codes collapse to `Error`.
        assert_eq!(status::status_from_raw(12345), NsiStatus::Error);
        assert_eq!(status::status_from_raw(-1), NsiStatus::Error);
    }

    #[test]
    fn version_mirror_round_trips() {
        let v = Version::new(3, 7);
        assert_eq!(Version::from(NsiVersion::from(v)), v);
    }

    #[test]
    fn clock_info_mirror_round_trips() {
        let c = ClockInfo {
            domain_id: 2,
            source: ClockSource::Ptp,
            nominal_rate_milli_hz: 30_000_000,
            est_offset_ns: -12,
            est_drift_ppb: 5,
            uncertainty_ns: 1000,
        };
        assert_eq!(NsiClockInfo::from(c).to_core(), c);
    }

    #[test]
    fn stim_ack_mirror_round_trips() {
        let a = StimAck {
            accepted: true,
            domain_id: 1,
            scheduled_ts: 999,
            uncertainty_ns: 42,
        };
        assert_eq!(StimAck::from(NsiStimAck::from(a)), a);
    }

    #[test]
    fn entry_signature_is_assignable() {
        // The entry fn must be coercible to the public `NsiDriverEntryFn` type.
        let _entry: NsiDriverEntryFn = nsi_driver_entry_v0;
    }

    #[test]
    fn vtable_is_repr_c_pointer_sized_fields() {
        // A populated vtable must be buildable in const-ish position; here we
        // simply confirm the struct is sized and the fn-pointer fields exist.
        assert!(core::mem::size_of::<NsiDriverVTable>() >= core::mem::size_of::<u32>());
    }
}
