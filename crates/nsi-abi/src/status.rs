//! The ABI status code.
//!
//! The C ABI status code is [`nsi_core::error::NsiStatus`] — it is already
//! `#[repr(i32)]`, append-only, with `Ok == 0` and all failures negative. We do
//! **not** redefine it here; we re-export it so FFI authors and the vtable share
//! exactly one definition. Conversions to/from the rich in-process
//! [`nsi_core::error::NsiError`] live in [`crate::convert`].

pub use nsi_core::error::NsiStatus;

/// Returns the raw `i32` discriminant of a [`NsiStatus`], as it crosses the C
/// boundary.
///
/// This is the canonical lowering used by every `extern "C"` shim: the vtable
/// functions return this `i32`, and [`status_from_raw`] decodes it on the far
/// side.
#[inline]
#[must_use]
pub fn status_to_raw(status: NsiStatus) -> i32 {
    status as i32
}

/// Decodes a raw `i32` returned by a vtable function back into an [`NsiStatus`].
///
/// Unknown / out-of-contract codes (a non-conforming driver) are mapped to
/// [`NsiStatus::Error`] so callers never observe an illegal discriminant.
#[must_use]
pub fn status_from_raw(raw: i32) -> NsiStatus {
    match raw {
        0 => NsiStatus::Ok,
        -2 => NsiStatus::InvalidArgument,
        -3 => NsiStatus::Unsupported,
        -4 => NsiStatus::InvalidState,
        -5 => NsiStatus::VersionMismatch,
        -6 => NsiStatus::ConfigRejected,
        -7 => NsiStatus::Overflow,
        -8 => NsiStatus::Timeout,
        -9 => NsiStatus::Io,
        // `-1` (the explicit catch-all) and any unknown code collapse here.
        _ => NsiStatus::Error,
    }
}
