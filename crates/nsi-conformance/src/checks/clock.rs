//! Device-clock and common-timebase monotonicity checks.
//!
//! Within a single clock `domain_id`, the raw `device_clock_ts` of sample 0 of
//! each frame MUST be non-decreasing in delivery order (the device clock does
//! not run backwards). Where the runtime has mapped a frame onto the common
//! base, the resulting `t_mono_ns` (when non-zero) MUST also be non-decreasing.
//!
//! A frame whose timing is degraded MUST advertise it: either a finite-but-grown
//! [`AcquisitionFrameHeader::sync_uncertainty_ns`] or the
//! [`nsi_core::FrameFlags::SYNC_DEGRADED`] flag — the bound is **surfaced, never
//! hidden**. We flag a frame that claims exact same-domain timing
//! (`sync_uncertainty_ns == 0`) yet also sets `SYNC_DEGRADED`, which is
//! self-contradictory.
//!
//! [`AcquisitionFrameHeader::sync_uncertainty_ns`]: nsi_core::AcquisitionFrameHeader::sync_uncertainty_ns

use crate::harness::FrameRecord;
use crate::report::{CheckOutcome, Violation};
use nsi_core::frame::SYNC_UNCERTAINTY_EXACT;
use nsi_core::FrameFlags;

/// Validates per-domain clock monotonicity and uncertainty consistency.
#[must_use]
pub fn check(frames: &[FrameRecord]) -> CheckOutcome {
    let mut outcome = CheckOutcome::pass();

    // Track last-seen device_clock_ts / t_mono_ns per domain.
    let mut last: Vec<(u16, u64, u64)> = Vec::new();

    for f in frames {
        let flags = FrameFlags::from_bits(f.flags);

        if f.sync_uncertainty_ns == SYNC_UNCERTAINTY_EXACT
            && flags.contains(FrameFlags::SYNC_DEGRADED)
        {
            outcome.push(Violation::new(
                "clock.uncertainty_contradiction",
                format!(
                    "seq={} claims exact timing yet sets SYNC_DEGRADED",
                    f.seq
                ),
            ));
        }

        if let Some(slot) = last.iter_mut().find(|(d, _, _)| *d == f.domain_id) {
            if f.device_clock_ts < slot.1 {
                outcome.push(Violation::new(
                    "clock.device_ts_monotonic",
                    format!(
                        "domain {} device_clock_ts went backwards: {} -> {} (seq={})",
                        f.domain_id, slot.1, f.device_clock_ts, f.seq
                    ),
                ));
            }
            // t_mono_ns == 0 means "not mapped"; only compare populated values.
            if f.t_mono_ns != 0 && slot.2 != 0 && f.t_mono_ns < slot.2 {
                outcome.push(Violation::new(
                    "clock.t_mono_monotonic",
                    format!(
                        "domain {} t_mono_ns went backwards: {} -> {} (seq={})",
                        f.domain_id, slot.2, f.t_mono_ns, f.seq
                    ),
                ));
            }
            slot.1 = f.device_clock_ts.max(slot.1);
            if f.t_mono_ns != 0 {
                slot.2 = f.t_mono_ns.max(slot.2);
            }
        } else {
            last.push((f.domain_id, f.device_clock_ts, f.t_mono_ns));
        }
    }

    outcome
}
