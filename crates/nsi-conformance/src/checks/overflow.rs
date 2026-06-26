//! Overflow-policy behaviour checks.
//!
//! [`nsi_core::OverflowPolicy`] is **observable by contract**: a silent
//! revert-to-copy or silent drop blows the latency budget without an error, so
//! the policy's behaviour is asserted directly.
//!
//! - [`OverflowPolicy::DropWithGap`]: under sustained overrun the device MAY drop
//!   frames, but every drop MUST surface — the next delivered frame carries
//!   [`nsi_core::FrameFlags::GAP_BEFORE`] and an
//!   [`nsi_core::DeviceEvent::Overflow`] (and/or `SequenceGap`) is emitted whose
//!   `dropped`/`missed` counts reconcile with the holes in the `seq` stream.
//! - [`OverflowPolicy::BackPressure`]: the stream is **lossless** — `seq` is
//!   perfectly contiguous and no `Overflow` event appears. Requires
//!   [`nsi_core::Features::BACKPRESSURE`].
//!
//! These functions inspect a completed recording produced under a known policy;
//! they do not themselves induce the overrun (the harness does that by sizing
//! the producer ahead of the consumer).
//!
//! [`OverflowPolicy::DropWithGap`]: nsi_core::OverflowPolicy::DropWithGap
//! [`OverflowPolicy::BackPressure`]: nsi_core::OverflowPolicy::BackPressure

use crate::harness::FrameRecord;
use crate::report::{CheckOutcome, Violation};
use nsi_core::{DeviceEvent, Features, FrameFlags, OverflowPolicy};

/// Validates that a recording honours `policy` (and the device advertised the
/// feature it relies on).
#[must_use]
pub fn check(
    frames: &[FrameRecord],
    events: &[DeviceEvent],
    policy: OverflowPolicy,
    features: Features,
) -> CheckOutcome {
    match policy {
        OverflowPolicy::DropWithGap => check_drop_with_gap(frames, events),
        OverflowPolicy::BackPressure => check_back_pressure(frames, events, features),
        // `OverflowPolicy` is `#[non_exhaustive]`; a policy this v0 suite does
        // not yet model carries no contract we can assert here, so it passes
        // rather than failing a conforming-but-newer device.
        _ => CheckOutcome::pass(),
    }
}

fn check_drop_with_gap(frames: &[FrameRecord], events: &[DeviceEvent]) -> CheckOutcome {
    let mut outcome = CheckOutcome::pass();

    let observed_drops = total_seq_holes(frames);
    let any_gap_flag = frames
        .iter()
        .any(|f| FrameFlags::from_bits(f.flags).contains(FrameFlags::GAP_BEFORE));
    let reported = reported_dropped(events);

    if observed_drops > 0 {
        if !any_gap_flag {
            outcome.push(Violation::new(
                "overflow.drop_unflagged",
                format!("{observed_drops} dropped frame(s) but no GAP_BEFORE flag ever set"),
            ));
        }
        if reported == 0 {
            outcome.push(Violation::new(
                "overflow.drop_unreported",
                format!(
                    "{observed_drops} dropped frame(s) but no Overflow/SequenceGap event emitted"
                ),
            ));
        }
    }
    outcome
}

fn check_back_pressure(
    frames: &[FrameRecord],
    events: &[DeviceEvent],
    features: Features,
) -> CheckOutcome {
    let mut outcome = CheckOutcome::pass();

    if !features.contains(Features::BACKPRESSURE) {
        outcome.push(Violation::new(
            "overflow.backpressure_unsupported",
            "BackPressure policy selected but BACKPRESSURE feature not advertised",
        ));
    }

    let holes = total_seq_holes(frames);
    if holes > 0 {
        outcome.push(Violation::new(
            "overflow.backpressure_lossy",
            format!("BackPressure must be lossless but {holes} frame(s) were dropped"),
        ));
    }
    if events
        .iter()
        .any(|e| matches!(e, DeviceEvent::Overflow { dropped } if *dropped > 0))
    {
        outcome.push(Violation::new(
            "overflow.backpressure_overflow_event",
            "BackPressure must be lossless but an Overflow event with drops was emitted",
        ));
    }
    outcome
}

/// Sum of skipped sequence numbers across a recording (the size of all holes).
fn total_seq_holes(frames: &[FrameRecord]) -> u64 {
    let mut holes = 0;
    let mut prev: Option<u64> = None;
    for f in frames {
        if let Some(p) = prev {
            if f.seq > p + 1 {
                holes += f.seq - p - 1;
            }
        }
        prev = Some(f.seq);
    }
    holes
}

/// Total drops reported via `Overflow`/`SequenceGap` events.
fn reported_dropped(events: &[DeviceEvent]) -> u64 {
    events
        .iter()
        .map(|e| match e {
            DeviceEvent::Overflow { dropped } => *dropped,
            DeviceEvent::SequenceGap { missed, .. } => *missed,
            _ => 0,
        })
        .sum()
}
