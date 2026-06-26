//! Monotonic time source for the harness.
//!
//! The harness measures wall-clock intervals with [`std::time::Instant`], which
//! wraps the platform monotonic clock (`CLOCK_MONOTONIC_RAW`-class). This module
//! exposes a tiny epoch helper so every timestamp in a run is relative to a
//! single, fixed reference captured at harness start.
//!
//! NB: this is the *harness'* notion of "now" for jitter measurement. It is
//! deliberately separate from [`nsi_core::clock::ClockInfo::map_to_common`],
//! which is owned by the (not-yet-present) runtime clock-sync service and is
//! `todo!()` in the core; the harness never calls it.

use std::time::Instant;

/// A monotonic epoch: a captured reference [`Instant`] against which the
/// harness reports nanosecond timestamps.
#[derive(Debug, Clone, Copy)]
pub struct MonoEpoch {
    origin: Instant,
}

impl MonoEpoch {
    /// Captures the current instant as the epoch origin.
    #[must_use]
    pub fn now() -> Self {
        Self {
            origin: Instant::now(),
        }
    }

    /// Nanoseconds elapsed since the epoch origin.
    ///
    /// Saturates at [`u64::MAX`] on the (multi-century) overflow boundary.
    #[must_use]
    pub fn elapsed_ns(&self) -> u64 {
        let d = self.origin.elapsed();
        u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
    }
}

impl Default for MonoEpoch {
    fn default() -> Self {
        Self::now()
    }
}
