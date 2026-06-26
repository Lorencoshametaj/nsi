//! # nsi-conformance — the suite that DEFINES NSI validity
//!
//! `nsi-core` *describes* the wire contract; this crate *enforces* it. A driver
//! is a conforming NSI v0 device **iff** it passes every check defined here when
//! driven through the [`nsi_core::NeuralDevice`] / [`nsi_core::FrameSink`]
//! traits. The checks are deliberately framed as reusable, allocation-free
//! library primitives so they can run both as this crate's own integration
//! tests (against a reference fixture) and, embedded, inside a vendor's own CI.
//!
//! ## What is asserted
//!
//! - **Sequence monotonicity & gap honesty** ([`checks::seq`]): `seq` strictly
//!   increases by 1 per delivered frame; every skip MUST surface
//!   [`nsi_core::FrameFlags::GAP_BEFORE`] on the next frame and a matching
//!   [`nsi_core::DeviceEvent::SequenceGap`]. Loss is never silent.
//! - **Device-clock monotonicity** ([`checks::clock`]): `device_clock_ts` is
//!   non-decreasing across frames within a domain, and `t_mono_ns`, when
//!   populated, is non-decreasing too.
//! - **Capability honesty** ([`checks::capability`]): a device never emits a
//!   `dtype`, channel count, planar layout, or stim behaviour it did not
//!   advertise in [`nsi_core::Capabilities`].
//! - **Zero allocation on the hot path** ([`alloc_guard`]): a counting global
//!   allocator (feature `track-alloc`) proves [`nsi_core::FrameSink::on_frame`]
//!   performs no heap traffic.
//! - **Overflow-policy behaviour** ([`checks::overflow`]): `DropWithGap` drops +
//!   flags a gap; `BackPressure` loses nothing.
//! - **Closed-loop equivalence** ([`checks::closed_loop`]): a stim issued at a
//!   scheduled time is acknowledged consistently and its effect lands within the
//!   advertised latency bound.
//!
//! ## Layering
//!
//! This crate has a single hard dependency: `nsi-core`. It is `std`/`core` only
//! and pulls in **no** external crates. The reference device fixture lives in
//! [`harness`] so the suite is self-contained today; once `nsi-driver-emu` and
//! `nsi-runtime` land, the integration tests retarget the real emulator without
//! any change to the checks themselves.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod alloc_guard;
pub mod checks;
pub mod harness;
pub mod report;

pub use report::{CheckOutcome, Violation};

/// Re-export of the exact core version this suite validates against.
///
/// A device whose [`nsi_core::Capabilities::core_version`] is not
/// [`is_compatible_with`](nsi_core::Version::is_compatible_with) this value is
/// out of scope for the v0 suite.
pub const SUITE_CORE_VERSION: nsi_core::Version = nsi_core::Version::CORE_V0;
