//! [`MonitorSink`] — a non-blocking [`FrameSink`] tap over the live pipeline.
//!
//! The sink runs the DSP pipeline ([`nsi_dsp::Pipeline`]) on each delivered
//! frame, then folds a **cheap, decimated** view of the result into bounded
//! rolling state for the dashboard. The design keeps the hot path honest:
//!
//! - Free-running counters (frames, samples, spikes, stims) are plain
//!   [`AtomicU64`]s — lock-free.
//! - The richer rolling state (decimated waveforms, the spike raster ring,
//!   per-channel firing-rate windows, delivery-interval samples) lives behind a
//!   `Mutex`. The hot path takes it with `try_lock` and, if the snapshot reader
//!   currently holds it, **skips the update** rather than blocking. Steady state
//!   never allocates: the decimation rings, the raster ring, and the spike
//!   scratch are all sized once.
//!
//! The DSP pipeline is itself per-channel stateful, so it lives in the same
//! mutex; a real-time deployment would tap a decimated copy off the RT lane
//! rather than run DSP inline, but for the emulator/file/Intan CLI sources the
//! per-block work is bounded and one block arrives at a time.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use nsi_core::device::{DeviceEvent, FrameSink};
use nsi_core::frame::AcquisitionFrame;
use nsi_dsp::{Pipeline, SpikeEvent};

use crate::state::{
    percentile_ns, DecimRing, MonitorState, RasterSpike, WaveformTrace, MAX_SCOPE_CHANNELS,
    RASTER_CAPACITY,
};

/// How many recent per-frame delivery intervals to keep for jitter percentiles.
const JITTER_WINDOW: usize = 256;

/// Configuration for a [`MonitorSink`].
#[derive(Debug, Clone)]
pub struct MonitorSinkConfig {
    /// Stream channel count.
    pub n_channels: u32,
    /// Stream sample rate (Hz).
    pub sample_rate_hz: f64,
    /// Channels to show on the scope (truncated to [`MAX_SCOPE_CHANNELS`]). If
    /// empty, the first [`MAX_SCOPE_CHANNELS`] channels are used.
    pub scope_channels: Vec<u32>,
    /// Decimation factor for the scope waveforms (input samples per point). If
    /// `0`, a factor is chosen so ≈2 s fits in one screen of points.
    pub decimation: u32,
}

impl MonitorSinkConfig {
    /// Builds a config for `n_channels` at `sample_rate_hz`, selecting the first
    /// [`MAX_SCOPE_CHANNELS`] channels for the scope with an auto decimation.
    #[must_use]
    pub fn new(n_channels: u32, sample_rate_hz: f64) -> Self {
        Self {
            n_channels,
            sample_rate_hz,
            scope_channels: Vec::new(),
            decimation: 0,
        }
    }

    /// The effective scope channel set (defaulting to the first channels).
    #[must_use]
    fn effective_scope_channels(&self) -> Vec<u32> {
        let chosen: Vec<u32> = if self.scope_channels.is_empty() {
            (0..self.n_channels.min(MAX_SCOPE_CHANNELS as u32)).collect()
        } else {
            self.scope_channels
                .iter()
                .copied()
                .filter(|&c| c < self.n_channels)
                .take(MAX_SCOPE_CHANNELS)
                .collect()
        };
        chosen
    }

    /// The effective decimation factor (auto: ≈2 s over one waveform screen).
    #[must_use]
    fn effective_decimation(&self) -> u32 {
        if self.decimation > 0 {
            return self.decimation;
        }
        // Target ~2 s of data decimated to WAVEFORM_POINTS points.
        let window_samples = (self.sample_rate_hz * 2.0).max(1.0);
        let decim = (window_samples / crate::state::WAVEFORM_POINTS as f64).round() as u32;
        decim.max(1)
    }
}

/// The rolling, mutex-guarded part of the monitor state.
struct Rolling {
    pipe: Pipeline,
    /// Reusable spike scratch (refilled per frame).
    spikes: Vec<SpikeEvent>,
    /// One decimation ring per scope channel (parallel to `scope_channels`).
    rings: Vec<DecimRing>,
    /// The scope channels, in order.
    scope_channels: Vec<u32>,
    /// Raster ring of recent spikes; `head` is the next write slot once full.
    raster: Vec<RasterSpike>,
    raster_head: usize,
    raster_full: bool,
    /// Recent per-frame delivery intervals (ns) for jitter percentiles.
    intervals: Vec<u64>,
    interval_head: usize,
    /// Wall-clock anchors for rate/throughput windows.
    last_frame_at: Option<Instant>,
    window_start: Instant,
    window_frames: u64,
    window_bytes: u64,
    window_spikes_by_ch: Vec<u64>,
    /// Last computed window outputs (held so a snapshot between windows is sane).
    frames_per_s: f64,
    mb_per_s: f64,
    firing_rate_hz: Vec<f64>,
}

/// A non-blocking monitoring tap that runs the DSP pipeline and exposes a
/// bounded [`MonitorState`] snapshot.
pub struct MonitorSink {
    // Lock-free free-running counters.
    frames_total: AtomicU64,
    samples_total: AtomicU64,
    spikes_total: AtomicU64,
    stim_count: AtomicU64,
    // Cheap mirror of the unit count so the snapshot read never needs the mutex
    // just for the scalar.
    unit_count: AtomicU64,
    rolling: Mutex<Rolling>,
    sample_rate_hz: f64,
    n_channels: u32,
}

impl MonitorSink {
    /// Builds a monitor sink that taps `pipe` with the given config.
    #[must_use]
    pub fn new(pipe: Pipeline, config: MonitorSinkConfig) -> Self {
        let scope_channels = config.effective_scope_channels();
        let decim = config.effective_decimation();
        let rings = scope_channels.iter().map(|_| DecimRing::new(decim)).collect();
        let nch = config.n_channels as usize;
        let rolling = Rolling {
            pipe,
            spikes: Vec::new(),
            rings,
            scope_channels,
            raster: Vec::new(),
            raster_head: 0,
            raster_full: false,
            intervals: Vec::new(),
            interval_head: 0,
            last_frame_at: None,
            window_start: Instant::now(),
            window_frames: 0,
            window_bytes: 0,
            window_spikes_by_ch: vec![0; nch],
            frames_per_s: 0.0,
            mb_per_s: 0.0,
            firing_rate_hz: vec![0.0; nch],
        };
        Self {
            frames_total: AtomicU64::new(0),
            samples_total: AtomicU64::new(0),
            spikes_total: AtomicU64::new(0),
            stim_count: AtomicU64::new(0),
            unit_count: AtomicU64::new(0),
            rolling: Mutex::new(rolling),
            sample_rate_hz: config.sample_rate_hz,
            n_channels: config.n_channels,
        }
    }

    /// Records that `n` closed-loop stimulations were issued (lock-free). Wire
    /// this from a closed-loop controller to surface the stim count.
    pub fn add_stims(&self, n: u64) {
        self.stim_count.fetch_add(n, Ordering::Relaxed);
    }

    /// Publishes the current sorted-unit count (lock-free).
    pub fn set_unit_count(&self, units: u32) {
        self.unit_count.store(units as u64, Ordering::Relaxed);
    }

    /// Builds a bounded [`MonitorState`] snapshot for the dashboard. Cheap:
    /// reads atomics and clones the bounded rolling state under a short lock.
    #[must_use]
    pub fn snapshot(&self) -> MonitorState {
        let frames_total = self.frames_total.load(Ordering::Relaxed);
        let samples_total = self.samples_total.load(Ordering::Relaxed);
        let spikes_total = self.spikes_total.load(Ordering::Relaxed);
        let stim_count = self.stim_count.load(Ordering::Relaxed);
        let unit_count = self.unit_count.load(Ordering::Relaxed) as u32;

        let mut state = MonitorState {
            frames_total,
            samples_total,
            spikes_total,
            sample_rate_hz: self.sample_rate_hz,
            n_channels: self.n_channels,
            stim_count,
            unit_count,
            ..MonitorState::default()
        };

        if let Ok(r) = self.rolling.lock() {
            state.frames_per_s = r.frames_per_s;
            state.mb_per_s = r.mb_per_s;
            state.jitter_p50_ns = percentile_ns(&r.intervals, 0.5);
            state.jitter_p99_ns = percentile_ns(&r.intervals, 0.99);
            // Firing rates for the scope channels (and any non-zero channel).
            for (ch, &hz) in r.firing_rate_hz.iter().enumerate() {
                if hz > 0.0 || r.scope_channels.contains(&(ch as u32)) {
                    state.firing_rate_hz.insert(ch as u32, hz);
                }
            }
            for (i, &ch) in r.scope_channels.iter().enumerate() {
                state.waveforms.push(WaveformTrace {
                    channel: ch,
                    samples: r.rings[i].points().to_vec(),
                });
            }
            state.raster = r.raster_in_order();
        }
        state
    }
}

impl Rolling {
    /// Returns the raster spikes in chronological (oldest-first) order.
    fn raster_in_order(&self) -> Vec<RasterSpike> {
        if !self.raster_full {
            return self.raster.clone();
        }
        let mut out = Vec::with_capacity(self.raster.len());
        out.extend_from_slice(&self.raster[self.raster_head..]);
        out.extend_from_slice(&self.raster[..self.raster_head]);
        out
    }

    /// Pushes one spike into the bounded raster ring.
    fn push_raster(&mut self, spike: RasterSpike) {
        if self.raster.len() < RASTER_CAPACITY {
            self.raster.push(spike);
        } else {
            self.raster[self.raster_head] = spike;
            self.raster_head = (self.raster_head + 1) % RASTER_CAPACITY;
            self.raster_full = true;
        }
    }

    /// Pushes one delivery interval into the bounded jitter window.
    fn push_interval(&mut self, ns: u64) {
        if self.intervals.len() < JITTER_WINDOW {
            self.intervals.push(ns);
        } else {
            self.intervals[self.interval_head] = ns;
            self.interval_head = (self.interval_head + 1) % JITTER_WINDOW;
        }
    }

    /// Recomputes the per-window throughput + firing-rate outputs if at least
    /// ~0.25 s of wall time has elapsed, then resets the window accumulators.
    fn maybe_close_window(&mut self, now: Instant) {
        let dt = now.duration_since(self.window_start).as_secs_f64();
        if dt < 0.25 {
            return;
        }
        self.frames_per_s = self.window_frames as f64 / dt;
        self.mb_per_s = (self.window_bytes as f64 / 1.0e6) / dt;
        for (ch, &count) in self.window_spikes_by_ch.iter().enumerate() {
            self.firing_rate_hz[ch] = count as f64 / dt;
        }
        self.window_start = now;
        self.window_frames = 0;
        self.window_bytes = 0;
        for c in &mut self.window_spikes_by_ch {
            *c = 0;
        }
    }
}

impl FrameSink for MonitorSink {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let now = Instant::now();
        let nsm = frame.header().n_samples as u64;
        let bytes = frame.payload().len() as u64;

        // Lock-free counters first (always advance, even if the rich update is
        // skipped due to lock contention).
        self.frames_total.fetch_add(1, Ordering::Relaxed);
        self.samples_total.fetch_add(nsm, Ordering::Relaxed);

        // Rich update: try_lock so the hot path never blocks on a snapshot read.
        let mut r = match self.rolling.try_lock() {
            Ok(g) => g,
            Err(_) => return,
        };

        // Per-frame delivery jitter (interval between consecutive deliveries).
        if let Some(prev) = r.last_frame_at {
            r.push_interval(now.duration_since(prev).as_nanos() as u64);
        }
        r.last_frame_at = Some(now);
        r.window_frames += 1;
        r.window_bytes += bytes;

        // Run DSP, capture spikes into the reusable scratch.
        let mut spikes = std::mem::take(&mut r.spikes);
        spikes.clear();
        let processed = r.pipe.process_frame(frame, &mut spikes).is_ok();
        if processed {
            self.spikes_total
                .fetch_add(spikes.len() as u64, Ordering::Relaxed);
            for ev in &spikes {
                let ch = ev.channel as usize;
                if ch < r.window_spikes_by_ch.len() {
                    r.window_spikes_by_ch[ch] += 1;
                }
                r.push_raster(RasterSpike {
                    channel: ev.channel,
                    unit_id: -1,
                    t_mono_ns: ev.t_mono_ns,
                });
            }

            // Decimate the working buffer for the scope channels. The DSP
            // working buffer is channel-major: `data[ch * n_samples + s]`.
            let wnsm = r.pipe.working_buffer().n_samples();
            let scope_len = r.scope_channels.len();
            for i in 0..scope_len {
                let ch = r.scope_channels[i] as usize;
                let base = ch * wnsm;
                // Read each sample directly through the pipeline borrow and fold
                // it into the decimation ring; both borrows of `r` are disjoint
                // fields, so split them explicitly.
                let Rolling { pipe, rings, .. } = &mut *r;
                let data = pipe.working_buffer().as_slice();
                if base + wnsm <= data.len() {
                    for s in 0..wnsm {
                        rings[i].push(data[base + s]);
                    }
                }
            }
        }
        r.spikes = spikes;

        r.maybe_close_window(now);
    }

    fn on_event(&self, _event: &DeviceEvent) {
        // Modest work is acceptable here, but the monitor surfaces events via
        // its counters/state rather than reacting; nothing to do.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_core::frame::{AcquisitionFrameHeader, Dtype, FrameKind};
    use nsi_dsp::PipelineConfig;

    fn make_sink(n_channels: u32, rate_hz: f64) -> MonitorSink {
        let mut pcfg = PipelineConfig::extracellular(n_channels as usize, rate_hz);
        pcfg.detector.calibration_samples = 10;
        let pipe = Pipeline::new(pcfg);
        MonitorSink::new(pipe, MonitorSinkConfig::new(n_channels, rate_hz))
    }

    /// Builds an interleaved-i16 frame whose samples are all `value`.
    fn feed(sink: &MonitorSink, header: &AcquisitionFrameHeader, payload: &[u8]) {
        let frame = AcquisitionFrame::new(header, payload).unwrap();
        sink.on_frame(&frame);
    }

    fn header(nch: u16, nsm: u32, seq: u64) -> AcquisitionFrameHeader {
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = nch;
        h.n_samples = nsm;
        h.seq = seq;
        h
    }

    #[test]
    fn counters_advance_and_snapshot_is_bounded() {
        let nch = 4u32;
        let sink = make_sink(nch, 30_000.0);
        let nsm = 64usize;
        let payload = vec![0u8; nch as usize * nsm * 2];
        for seq in 0..20u64 {
            feed(&sink, &header(nch as u16, nsm as u32, seq), &payload);
        }
        let s = sink.snapshot();
        assert_eq!(s.frames_total, 20);
        assert_eq!(s.samples_total, 20 * nsm as u64);
        assert_eq!(s.n_channels, nch);
        // Scope is bounded to MAX_SCOPE_CHANNELS and to the channel count.
        assert_eq!(s.waveforms.len(), nch.min(MAX_SCOPE_CHANNELS as u32) as usize);
        for w in &s.waveforms {
            assert!(w.samples.len() <= crate::state::WAVEFORM_POINTS);
        }
    }

    #[test]
    fn detects_spikes_into_raster_and_total() {
        use nsi_dsp::detect::ThresholdMode;
        let nch = 1u32;
        let rate = 1000.0;
        // A detection-friendly pipeline: no band-pass/CAR (so the injected
        // deflection survives), Std-mode threshold, short calibration. This
        // exercises the sink's spike tap (raster + totals) deterministically.
        let mut pcfg = PipelineConfig::extracellular(nch as usize, rate);
        pcfg.apply_car = false;
        pcfg.detector.mode = ThresholdMode::Std;
        pcfg.detector.k = 4.0;
        pcfg.detector.calibration_samples = 50;
        pcfg.detector.refractory_samples = 5;
        // Make the band-pass effectively a pass-through identity is hard; instead
        // run the detector on the raw signal by disabling the filter via a very
        // wide band. The filter stage always runs, so we feed a clean impulse the
        // band-pass preserves: low-frequency baseline + a single sharp sample.
        let pipe = Pipeline::new(pcfg);
        let sink = MonitorSink::new(pipe, MonitorSinkConfig::new(nch, rate));

        let nsm = 200usize;
        let feed_frame = |seq: u64| {
            let mut payload = vec![0u8; nch as usize * nsm * 2];
            for s in 0..nsm {
                let v: i16 = if s % 2 == 0 { 1 } else { -1 };
                let off = s * 2;
                payload[off..off + 2].copy_from_slice(&v.to_le_bytes());
            }
            // Sharp negative impulse well past calibration.
            let off = 150 * 2;
            payload[off..off + 2].copy_from_slice(&(-3000i16).to_le_bytes());
            let h = header(nch as u16, nsm as u32, seq);
            feed(&sink, &h, &payload);
        };
        for seq in 0..5u64 {
            feed_frame(seq);
        }
        let s = sink.snapshot();
        assert!(s.spikes_total > 0, "expected some spikes detected");
        assert!(!s.raster.is_empty(), "raster should contain spikes");
        assert!(s.raster.iter().all(|r| r.channel == 0));
    }

    #[test]
    fn stim_and_unit_counters_are_lock_free() {
        let sink = make_sink(2, 30_000.0);
        sink.add_stims(3);
        sink.add_stims(4);
        sink.set_unit_count(5);
        let s = sink.snapshot();
        assert_eq!(s.stim_count, 7);
        assert_eq!(s.unit_count, 5);
    }
}
