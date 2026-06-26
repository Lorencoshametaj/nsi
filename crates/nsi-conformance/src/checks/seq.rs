//! Sequence monotonicity and gap-honesty checks.
//!
//! The contract (locked core, §frame): `seq` is a per-stream monotonic frame
//! counter. Across consecutively delivered frames it MUST increase by exactly 1.
//! When the producer *cannot* deliver every frame (a real loss, e.g. an
//! overflow under `DropWithGap`), the loss MUST be **surfaced, never silent**:
//!
//! 1. the first frame after the gap carries [`nsi_core::FrameFlags::GAP_BEFORE`], and
//! 2. a matching [`nsi_core::DeviceEvent::SequenceGap`] is emitted whose `seq`
//!    equals that frame's `seq` and whose `missed` equals the count of skipped
//!    sequence numbers.
//!
//! A `seq` that goes backwards or repeats is always a violation.

use crate::harness::FrameRecord;
use crate::report::{CheckOutcome, Violation};
use nsi_core::{DeviceEvent, FrameFlags};

/// Validates sequence monotonicity and gap honesty over a recording.
#[must_use]
pub fn check(frames: &[FrameRecord], events: &[DeviceEvent]) -> CheckOutcome {
    let mut outcome = CheckOutcome::pass();

    let mut prev: Option<u64> = None;
    for f in frames {
        let flags = FrameFlags::from_bits(f.flags);
        if let Some(p) = prev {
            if f.seq <= p {
                outcome.push(Violation::new(
                    "seq.monotonic",
                    format!("seq did not strictly increase: {p} then {}", f.seq),
                ));
            } else if f.seq == p + 1 {
                // Contiguous — there MUST NOT be a spurious gap flag.
                if flags.contains(FrameFlags::GAP_BEFORE) {
                    outcome.push(Violation::new(
                        "seq.spurious_gap_flag",
                        format!("GAP_BEFORE set on contiguous frame seq={}", f.seq),
                    ));
                }
            } else {
                // A jump: this is a real loss and MUST be surfaced.
                let missed = f.seq - p - 1;
                if !flags.contains(FrameFlags::GAP_BEFORE) {
                    outcome.push(Violation::new(
                        "seq.silent_loss",
                        format!(
                            "seq jumped {p} -> {} ({missed} missed) without GAP_BEFORE flag",
                            f.seq
                        ),
                    ));
                }
                if !has_matching_gap_event(events, f.seq, missed) {
                    outcome.push(Violation::new(
                        "seq.gap_event_missing",
                        format!(
                            "no SequenceGap event matching seq={} missed={missed}",
                            f.seq
                        ),
                    ));
                }
            }
        }
        prev = Some(f.seq);
    }

    // Any SequenceGap event must correspond to an actual flagged gap in the
    // stream — a device may not fabricate gaps it did not take.
    for ev in events {
        if let DeviceEvent::SequenceGap { seq, missed } = ev {
            if !frame_flags_gap_at(frames, *seq) {
                outcome.push(Violation::new(
                    "seq.gap_event_unbacked",
                    format!(
                        "SequenceGap(seq={seq}, missed={missed}) has no GAP_BEFORE frame at seq={seq}"
                    ),
                ));
            }
        }
    }

    outcome
}

fn has_matching_gap_event(events: &[DeviceEvent], seq: u64, missed: u64) -> bool {
    events.iter().any(|e| {
        matches!(
            e,
            DeviceEvent::SequenceGap { seq: s, missed: m } if *s == seq && *m == missed
        )
    })
}

fn frame_flags_gap_at(frames: &[FrameRecord], seq: u64) -> bool {
    frames
        .iter()
        .any(|f| f.seq == seq && FrameFlags::from_bits(f.flags).contains(FrameFlags::GAP_BEFORE))
}
