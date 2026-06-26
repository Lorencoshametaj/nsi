//! The conformance checks themselves.
//!
//! Each submodule defines one family of invariants as pure functions over a
//! recording (a [`crate::harness::FrameRecord`] slice + [`nsi_core::DeviceEvent`]
//! slice) or over live device state. They return a [`crate::report::CheckOutcome`]
//! and never panic on a conformance failure — the caller decides how to surface
//! it.

pub mod capability;
pub mod clock;
pub mod closed_loop;
pub mod overflow;
pub mod seq;

use crate::harness::{FrameRecord, RecordingSink};
use crate::report::CheckOutcome;
use nsi_core::{Capabilities, DeviceEvent};

/// Runs the full recording-based suite (seq, clock, capability) over one
/// completed [`RecordingSink`] and the device's advertised [`Capabilities`].
///
/// Overflow-policy and closed-loop checks are driven separately because they
/// require steering the device, not just observing a passive recording.
#[must_use]
pub fn run_recording_suite(sink: &RecordingSink, caps: &Capabilities) -> CheckOutcome {
    let frames = sink.frames();
    let events = sink.events();
    run_recording_suite_slices(&frames, &events, caps)
}

/// Slice-level entry point for the recording suite (no sink dependency), so
/// callers can replay captured traces.
#[must_use]
pub fn run_recording_suite_slices(
    frames: &[FrameRecord],
    events: &[DeviceEvent],
    caps: &Capabilities,
) -> CheckOutcome {
    let mut outcome = CheckOutcome::pass();
    outcome.merge(seq::check(frames, events));
    outcome.merge(clock::check(frames));
    outcome.merge(capability::check(frames, caps));
    outcome
}
