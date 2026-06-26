//! Lossy/lossless conversions between the rich core types and ABI status codes.
//!
//! The C ABI can only carry a status discriminant, so the rich
//! [`nsi_core::error::NsiError`] context (the static `&str` detail, the
//! mismatched versions) is collapsed to an [`NsiStatus`] at the boundary and
//! reconstructed (without that context) on the far side.

use nsi_core::error::{NsiError, NsiStatus};
use nsi_core::version::Version;

/// Maps an ABI [`NsiStatus`] back into an [`nsi_core::error::Result`].
///
/// `Ok` becomes `Ok(())`; every error code becomes the corresponding
/// [`NsiError`] variant with a generic, static detail string (the original
/// context does not cross the ABI). [`NsiStatus::VersionMismatch`] is
/// reconstructed with [`Version::CORE_V0`] placeholders, since the specific
/// versions are not transported.
pub fn status_to_result(status: NsiStatus) -> nsi_core::error::Result<()> {
    match status {
        NsiStatus::Ok => Ok(()),
        NsiStatus::Error => Err(NsiError::Io("driver reported an unspecified error")),
        NsiStatus::InvalidArgument => Err(NsiError::InvalidArgument("rejected by driver")),
        NsiStatus::Unsupported => Err(NsiError::Unsupported("unsupported by driver")),
        NsiStatus::InvalidState => Err(NsiError::InvalidState("illegal state for driver call")),
        NsiStatus::VersionMismatch => Err(NsiError::VersionMismatch {
            required: Version::CORE_V0,
            offered: Version::CORE_V0,
        }),
        NsiStatus::ConfigRejected => Err(NsiError::ConfigRejected("rejected by driver")),
        NsiStatus::Overflow => Err(NsiError::Overflow),
        NsiStatus::Timeout => Err(NsiError::Timeout),
        NsiStatus::Io => Err(NsiError::Io("driver i/o error")),
        // `NsiStatus` is `#[non_exhaustive]`; treat any future code defensively.
        _ => Err(NsiError::Io("unknown driver status")),
    }
}

/// Lowers an [`nsi_core::error::Result`] to a raw ABI status code, for a Rust
/// driver implementing the vtable in terms of a `dyn NeuralDevice`.
#[must_use]
pub fn result_to_status<T>(r: &nsi_core::error::Result<T>) -> NsiStatus {
    match r {
        Ok(_) => NsiStatus::Ok,
        Err(e) => e.status(),
    }
}
