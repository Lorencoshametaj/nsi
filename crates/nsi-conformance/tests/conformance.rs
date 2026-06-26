//! End-to-end conformance integration tests.
//!
//! These run the conformance suite against the in-crate reference fixtures
//! ([`MockDevice`], scripted frames) and assert that:
//!
//! - an honest device passes every recording-based check;
//! - an honest gap (surfaced via `GAP_BEFORE` + a `SequenceGap` event) passes,
//!   while a *silent* loss is caught;
//! - a device that emits an undeclared dtype / over-large channel count is caught
//!   by the capability check;
//! - the recording sink's `on_frame` performs **no** heap allocation (proved by
//!   the counting global allocator installed under the `track-alloc` feature);
//! - the closed-loop stim round-trip is acknowledged within the advertised bound.
//!
//! This target requires `--features track-alloc` (see the crate manifest's
//! `[[test]]` gate) so the `#[global_allocator]` instrumentation is live.

use nsi_conformance::alloc_guard;
use nsi_conformance::checks::{self, closed_loop, overflow};
use nsi_conformance::harness::{honest_i16_script, MockDevice, RecordingSink, ScriptedFrame};

use nsi_core::device::{OverflowPolicy, StimCaps};
use nsi_core::frame::{AcquisitionFrameHeader, Dtype, FrameFlags, FrameKind};
use nsi_core::stim::StimAck;
use nsi_core::{Features, NeuralDevice, StreamConfig, Version};

/// A default i16 stream config the MockDevice accepts.
fn cfg() -> StreamConfig {
    StreamConfig {
        version: Version::CORE_V0,
        n_channels: 32,
        sample_rate_milli_hz: 30_000_000,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: 64,
    }
}

/// Drives `device` through open/start/stop, recording into a fresh sink.
fn record(device: &mut MockDevice) -> RecordingSink {
    let sink = RecordingSink::with_capacity(1024, 64);
    device.open(&cfg()).expect("open");
    device.start(&sink).expect("start");
    device.stop().expect("stop");
    sink
}

#[test]
fn honest_device_passes_full_suite() {
    let script = honest_i16_script(0, 16, 32, 64);
    let mut device = MockDevice::new(script);
    let sink = record(&mut device);

    let caps = device.capabilities().clone();
    let outcome = checks::run_recording_suite(&sink, &caps);
    outcome.assert_pass();

    assert_eq!(sink.len(), 16, "all 16 frames recorded");
    assert_eq!(sink.overrun(), 0, "no recorder overrun");
}

#[test]
fn honest_surfaced_gap_passes() {
    // Build a script that loses frame seq=8: the post-gap frame (seq=9) carries
    // GAP_BEFORE, and MockDevice emits the matching SequenceGap event on the
    // seq jump. A surfaced loss is conforming.
    let mut script = honest_i16_script(0, 16, 32, 64);
    // Remove seq=8 (index 8) to create a one-frame hole.
    script.remove(8);
    // The new frame at that position is seq=9 — flag the gap on it.
    script[8].header.flags = FrameFlags::GAP_BEFORE.bits();

    let mut device = MockDevice::new(script);
    let sink = record(&mut device);

    let caps = device.capabilities().clone();
    let frames = sink.frames();
    let events = sink.events();

    // The seq check must pass: the loss is flagged and a matching event exists.
    checks::seq::check(&frames, &events).assert_pass();
    // And the full suite passes too.
    checks::run_recording_suite_slices(&frames, &events, &caps).assert_pass();
}

#[test]
fn silent_loss_is_caught() {
    // Same hole, but the post-gap frame does NOT set GAP_BEFORE: a silent loss.
    let mut script = honest_i16_script(0, 16, 32, 64);
    script.remove(8); // drop seq=8; seq jumps 7 -> 9 with no flag set.

    let mut device = MockDevice::new(script);
    let sink = record(&mut device);

    let frames = sink.frames();
    let events = sink.events();
    let outcome = checks::seq::check(&frames, &events);
    assert!(!outcome.passed(), "silent loss must be flagged");
    assert!(
        outcome
            .violations()
            .iter()
            .any(|v| v.code == "seq.silent_loss"),
        "expected seq.silent_loss, got: {outcome}"
    );
}

#[test]
fn undeclared_dtype_is_caught() {
    // The MockDevice advertises only i16; script a frame claiming f32.
    let n_channels: u16 = 8;
    let n_samples: u32 = 16;
    let payload_len = n_channels as usize * n_samples as usize * Dtype::F32.size();
    let mut header = AcquisitionFrameHeader::zeroed();
    header.frame_kind = FrameKind::Acquisition as u8;
    header.dtype = Dtype::F32 as u8; // undeclared by the device
    header.n_channels = n_channels;
    header.n_samples = n_samples;
    header.seq = 0;
    let frame = ScriptedFrame {
        header,
        payload: vec![0u8; payload_len],
    };

    let mut device = MockDevice::new(vec![frame]);
    let sink = record(&mut device);

    let caps = device.capabilities().clone();
    let frames = sink.frames();
    let outcome = checks::capability::check(&frames, &caps);
    assert!(!outcome.passed(), "undeclared dtype must be caught");
    assert!(
        outcome.violations().iter().any(|v| v.code == "capability.dtype"),
        "expected capability.dtype, got: {outcome}"
    );
}

#[test]
fn hot_path_recording_is_allocation_free() {
    // Drive the device and prove the recording sink's on_frame did not allocate
    // during the start() playback. The counting global allocator (track-alloc)
    // observes the whole start() span here.
    let script = honest_i16_script(0, 64, 32, 64);
    let mut device = MockDevice::new(script);
    let sink = RecordingSink::with_capacity(128, 16);
    device.open(&cfg()).expect("open");

    alloc_guard::install(); // reset counters to begin a clean window
    let outcome = alloc_guard::assert_no_alloc(|| {
        device.start(&sink).expect("start");
    });
    device.stop().expect("stop");

    assert_eq!(sink.len(), 64);
    outcome.assert_pass();
}

#[test]
fn drop_with_gap_recording_is_consistent() {
    // A surfaced single-frame drop must satisfy the DropWithGap policy check.
    let mut script = honest_i16_script(0, 12, 16, 32);
    script.remove(5); // lose seq=5
    script[5].header.flags = FrameFlags::GAP_BEFORE.bits(); // seq=6 flags the gap

    let mut device = MockDevice::new(script);
    let sink = record(&mut device);

    let frames = sink.frames();
    let events = sink.events();
    overflow::check(&frames, &events, OverflowPolicy::DropWithGap, Features::EMPTY).assert_pass();
}

#[test]
fn closed_loop_acquisition_only_rejects_stim() {
    // The default MockDevice is acquisition-only: stim must be Unsupported.
    let mut device = MockDevice::new(honest_i16_script(0, 1, 8, 8));
    device.open(&cfg()).expect("open");
    closed_loop::check(&mut device, 1_000_000).assert_pass();
}

#[test]
fn closed_loop_stim_capable_acks_within_bound() {
    // A stim-capable mock that acks exactly at the requested schedule, with a
    // quantified uncertainty — the conforming closed-loop round-trip.
    let schedule_ts = 5_000_000u64;
    let caps = StimCaps {
        max_targets: 1024,
        max_amplitude_uA: 1_000,
        arbitrary: true,
        latency_bound_ns: 1_000_000,
    };
    let ack = StimAck {
        accepted: true,
        domain_id: 0,
        scheduled_ts: schedule_ts, // exactly on time
        uncertainty_ns: 100,
    };
    let mut device = MockDevice::new(honest_i16_script(0, 1, 8, 8)).with_stim(caps, ack);
    device.open(&cfg()).expect("open");
    closed_loop::check(&mut device, schedule_ts).assert_pass();
}
