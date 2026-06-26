//! Error model for the NSI core.
//!
//! [`NsiStatus`] is the `#[repr(i32)]` status code that crosses the stable C
//! ABI (it mirrors the `NsiStatus` enum in the vtable contract). [`NsiError`]
//! is the rich, idiomatic Rust error used in-process; it lowers losslessly to
//! an [`NsiStatus`] for the FFI boundary.

use crate::version::Version;

/// Stable, `#[repr(i32)]` status code carried across the C ABI.
///
/// Discriminants are part of the locked ABI contract and are append-only:
/// `Ok == 0`, all error variants are negative so that `status < 0` is a uniform
/// "did it fail?" predicate in C consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[non_exhaustive]
pub enum NsiStatus {
    /// Success.
    Ok = 0,
    /// Catch-all unspecified failure.
    Error = -1,
    /// An argument was malformed or out of range.
    InvalidArgument = -2,
    /// The requested capability is not supported by this device.
    Unsupported = -3,
    /// The device/stream is not in a state where this call is legal
    /// (e.g. `stimulate` before `open`, or `start` while already started).
    InvalidState = -4,
    /// Producer/consumer `(domain, opset)` version skew. Hard, explicit error.
    VersionMismatch = -5,
    /// The requested [`StreamConfig`](crate::device::StreamConfig) is not
    /// satisfiable given the device [`Capabilities`](crate::device::Capabilities).
    ConfigRejected = -6,
    /// A hot-path lane overflowed and the configured policy dropped data.
    Overflow = -7,
    /// The operation exceeded its declared timing/latency bound.
    Timeout = -8,
    /// An underlying device/transport I/O error.
    Io = -9,
}

impl NsiStatus {
    /// Returns `true` for [`NsiStatus::Ok`].
    #[inline]
    #[must_use]
    pub const fn is_ok(self) -> bool {
        matches!(self, NsiStatus::Ok)
    }
}

/// The idiomatic, in-process NSI error.
///
/// Crosses module boundaries with full context; lower it to [`NsiStatus`] at
/// the C-ABI boundary via [`NsiError::status`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NsiError {
    /// An argument was malformed or out of range.
    InvalidArgument(&'static str),
    /// A capability required by the call is absent.
    Unsupported(&'static str),
    /// The device/stream was in an illegal state for this call.
    InvalidState(&'static str),
    /// Producer/consumer version skew detected at negotiation.
    VersionMismatch {
        /// Version requested/required by the peer.
        required: Version,
        /// Version offered by this endpoint.
        offered: Version,
    },
    /// The proposed stream configuration was rejected by the device.
    ConfigRejected(&'static str),
    /// A hot-path lane overflowed; data was dropped per the edge policy.
    Overflow,
    /// The operation exceeded its declared timing bound.
    Timeout,
    /// An underlying I/O / transport error.
    Io(&'static str),
}

impl NsiError {
    /// Lowers this error to its stable [`NsiStatus`] for the C ABI.
    #[must_use]
    pub const fn status(&self) -> NsiStatus {
        match self {
            NsiError::InvalidArgument(_) => NsiStatus::InvalidArgument,
            NsiError::Unsupported(_) => NsiStatus::Unsupported,
            NsiError::InvalidState(_) => NsiStatus::InvalidState,
            NsiError::VersionMismatch { .. } => NsiStatus::VersionMismatch,
            NsiError::ConfigRejected(_) => NsiStatus::ConfigRejected,
            NsiError::Overflow => NsiStatus::Overflow,
            NsiError::Timeout => NsiStatus::Timeout,
            NsiError::Io(_) => NsiStatus::Io,
        }
    }
}

impl core::fmt::Display for NsiError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            NsiError::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            NsiError::Unsupported(m) => write!(f, "unsupported: {m}"),
            NsiError::InvalidState(m) => write!(f, "invalid state: {m}"),
            NsiError::VersionMismatch { required, offered } => {
                write!(f, "version mismatch: required {required}, offered {offered}")
            }
            NsiError::ConfigRejected(m) => write!(f, "config rejected: {m}"),
            NsiError::Overflow => write!(f, "hot-path lane overflow"),
            NsiError::Timeout => write!(f, "operation timed out"),
            NsiError::Io(m) => write!(f, "i/o error: {m}"),
        }
    }
}

impl std::error::Error for NsiError {}

/// The crate-wide result alias.
pub type Result<T, E = NsiError> = core::result::Result<T, E>;
