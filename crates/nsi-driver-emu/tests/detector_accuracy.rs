//! Instrumentation + regression: the nsi-dsp spike detector's detected rate on
//! the synthetic `Extracellular` signal must track the emulator's *true*
//! injected spike rate (known exactly via
//! [`WaveformParams::true_spike_count`]).
//!
//! These tests reproduce the demo's pipeline (300–6000 Hz band-pass, common
//! reference over all channels, default detector) over a multi-channel record
//! and compare the detected spike count to the true injected spikes. They guard
//! two distinct over-count bugs that together produced a ~5× over-detection:
//!
//! 1. **CAR spike leakage.** The original common-*average* reference subtracted
//!    the per-sample cross-channel *mean*; on few channels with large spikes a
//!    spike on one channel leaked `spike / n_channels` onto *every other*
//!    channel, manufacturing false detections there. The fix is the robust
//!    common-*median* reference (CMR), which a single channel's spike cannot
//!    move. [`car_median_does_not_leak_spike_across_channels`] guards it.
//! 2. **Band-pass ringing doublets.** A near-full-scale spike rang after its
//!    trough and re-crossed threshold ~2 ms later, double-counting itself. The
//!    fix is realistic template amplitudes (~8–18× the filtered noise σ) plus a
//!    2 ms detector refractory. [`detected_rate_tracks_true_rate`] guards it.
//!
//! Detected counts are compared against the **armed-region** true count — the
//! true spikes whose onset falls after the detector's calibration window — so
//! the comparison is apples-to-apples (the detector cannot emit during
//! calibration, but `true_spike_count` counts from sample 0).

use nsi_driver_emu::WaveformParams;
use nsi_dsp::{
    BandpassFilter, CommonAverageReference, SpikeDetector, SpikeDetectorConfig, SpikeEvent,
};

const FS: f64 = 30_000.0;
const N: usize = 51_200; // ~1.707 s per channel, matching the nsid demo.
const NCH: usize = 8; // demo default channel count.

/// Calibration window used by the tests (a quarter of the record), matching the
/// CLI/demo's `calibration_samples = total / 4` clamp.
fn calib_samples() -> u64 {
    (N / 4) as u64
}

/// Build the raw channel-major signal: `buf[ch * N + s]`.
fn build_signal(params: &WaveformParams, n_channels: usize, n: usize) -> Vec<f32> {
    let mut buf = vec![0.0f32; n_channels * n];
    for ch in 0..n_channels {
        for s in 0..n {
            buf[ch * n + s] = params.sample(ch as u32, s as u64, FS) as f32;
        }
    }
    buf
}

/// True injected spikes per channel whose onset lands in the **armed** region
/// `[calib, N)` — i.e. after calibration, where the detector can actually emit.
/// Computed exactly as `true_spike_count(N) - true_spike_count(calib)`.
fn armed_true_per_channel(params: &WaveformParams, n_channels: usize, n: usize) -> Vec<usize> {
    let calib = calib_samples();
    (0..n_channels)
        .map(|ch| {
            params.true_spike_count(ch as u32, n as u64, FS)
                - params.true_spike_count(ch as u32, calib, FS)
        })
        .collect()
}

/// Run the demo pipeline (bandpass -> CMR -> detect) and return the detected
/// events (only those in the armed region are returned).
fn detect_events(signal: &[f32], n_channels: usize, det_cfg: SpikeDetectorConfig) -> Vec<SpikeEvent> {
    let n = signal.len() / n_channels;
    let mut data = signal.to_vec();
    let mut filt = BandpassFilter::new(n_channels, 300.0, 6000.0, FS);
    filt.process_chunk(&mut data, n_channels, n);
    let mut car = CommonAverageReference::new();
    car.process_chunk(&mut data, n_channels, n);
    let mut det = SpikeDetector::new(n_channels, det_cfg);
    let mut out: Vec<SpikeEvent> = Vec::new();
    det.process_chunk(&data, n_channels, n, 0, 0, &mut out);
    let calib = calib_samples();
    out.retain(|e| e.sample_index >= calib);
    out
}

/// Detected count per channel (armed region).
fn detected_per_channel(events: &[SpikeEvent], n_channels: usize) -> Vec<usize> {
    let mut per = vec![0usize; n_channels];
    for e in events {
        per[e.channel as usize] += 1;
    }
    per
}

fn default_cfg() -> SpikeDetectorConfig {
    let mut cfg = SpikeDetectorConfig::default();
    // Match the demo/CLI: short calibration so most of the record is armed.
    cfg.calibration_samples = ((N / 4).max(1)) as u32;
    cfg
}

#[test]
fn detected_rate_tracks_true_rate() {
    let params = WaveformParams::default();
    let true_per = armed_true_per_channel(&params, NCH, N);
    let true_total: usize = true_per.iter().sum();
    let signal = build_signal(&params, NCH, N);
    let events = detect_events(&signal, NCH, default_cfg());
    let det_per = detected_per_channel(&events, NCH);
    let detected: usize = det_per.iter().sum();

    let armed_secs = (N as u64 - calib_samples()) as f64 / FS;
    eprintln!(
        "armed_true={true_total} ({:.2} Hz/ch)  detected={detected} ({:.2} Hz/ch)  ratio={:.3}",
        true_total as f64 / armed_secs / NCH as f64,
        detected as f64 / armed_secs / NCH as f64,
        detected as f64 / true_total.max(1) as f64
    );
    for (ch, (t, d)) in true_per.iter().zip(&det_per).enumerate() {
        eprintln!("  ch{ch}: true={t:>3}  detected={d:>3}");
    }

    assert!(true_total > 0, "emulator must inject spikes at default rate");

    // (a) Total within +/-15% of true (the over-count bug was ~5x).
    let ratio = detected as f64 / true_total as f64;
    assert!(
        (0.85..=1.15).contains(&ratio),
        "detected within +/-15% of true: true={true_total} detected={detected} ratio={ratio:.3}"
    );

    // (b) Per channel: no gross over-count (each channel <= 1.4x its true count;
    // the CAR-leakage bug forced EVERY channel to ~50 regardless of truth) and
    // no gross miss (each channel >= 0.6x its true count).
    for (ch, (&t, &d)) in true_per.iter().zip(&det_per).enumerate() {
        let r = d as f64 / t.max(1) as f64;
        assert!(r <= 1.4, "ch{ch} over-detected: true={t} detected={d} ratio={r:.2}");
        assert!(r >= 0.6, "ch{ch} grossly missed: true={t} detected={d} ratio={r:.2}");
    }
}

#[test]
fn zero_rate_yields_no_detections() {
    let params = WaveformParams {
        spike_rate_hz: 0.0,
        ..WaveformParams::default()
    };
    let signal = build_signal(&params, NCH, N);
    let events = detect_events(&signal, NCH, default_cfg());
    let detected = events.len();

    let det_hz = detected as f64 / (N as f64 / FS) / NCH as f64;
    eprintln!("zero-rate detected={detected} ({det_hz:.3} Hz/ch)");
    assert!(
        det_hz < 1.0,
        "baseline noise must not trigger: {detected} detections ({det_hz:.3} Hz/ch)"
    );
}

#[test]
fn real_spikes_are_not_grossly_missed() {
    let params = WaveformParams {
        spike_rate_hz: 20.0,
        ..WaveformParams::default()
    };
    let true_per = armed_true_per_channel(&params, NCH, N);
    let true_total: usize = true_per.iter().sum();
    let signal = build_signal(&params, NCH, N);
    let events = detect_events(&signal, NCH, default_cfg());
    let detected = events.len();

    eprintln!("20Hz: armed_true={true_total} detected={detected}");
    let ratio = detected as f64 / true_total.max(1) as f64;
    assert!(
        ratio >= 0.7,
        "must not grossly miss real spikes: true={true_total} detected={detected} ratio={ratio:.3}"
    );
    // And still no runaway over-count at the higher rate.
    assert!(
        ratio <= 1.3,
        "must not over-detect at 20 Hz: true={true_total} detected={detected} ratio={ratio:.3}"
    );
}

#[test]
fn car_median_does_not_leak_spike_across_channels() {
    // The decisive CAR-leakage regression. Build a signal where exactly ONE
    // channel carries the emulator's spikes and all others are pure baseline
    // noise. With the robust common-median reference the spiking channel's
    // events must NOT leak onto the quiet channels; the mean reference would
    // have produced a detection on each quiet channel per spike.
    let spiking = 3usize;
    let base = WaveformParams::default();
    let mut buf = vec![0.0f32; NCH * N];
    for ch in 0..NCH {
        // One channel spikes; the rest are pure noise. Give every channel a
        // distinct sub-seed so the quiet channels carry independent noise (not
        // identical traces), as real electrodes would.
        let pc = WaveformParams {
            spike_rate_hz: if ch == spiking { 12.0 } else { 0.0 },
            seed: base.seed ^ (ch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            ..base
        };
        for s in 0..N {
            buf[ch * N + s] = pc.sample(ch as u32, s as u64, FS) as f32;
        }
    }

    let events = detect_events(&buf, NCH, default_cfg());
    let det_per = detected_per_channel(&events, NCH);
    eprintln!("CMR leak test: per-channel detections = {det_per:?} (only ch{spiking} should fire)");

    // The spiking channel detects its spikes.
    assert!(
        det_per[spiking] > 0,
        "spiking channel {spiking} should detect its own spikes: {det_per:?}"
    );
    // Quiet channels must stay essentially silent — a couple of stray noise
    // detections over ~1.7 s are tolerable, a per-spike leak (tens) is not.
    let armed_secs = (N as u64 - calib_samples()) as f64 / FS;
    for (ch, &d) in det_per.iter().enumerate() {
        if ch == spiking {
            continue;
        }
        let hz = d as f64 / armed_secs;
        assert!(
            hz < 1.0,
            "no cross-channel leak onto quiet channel {ch}: {d} detections ({hz:.2} Hz)"
        );
    }
}
