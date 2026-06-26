//! Threshold spike detection with per-channel adaptive threshold + refractory.

/// How the per-channel detection threshold is estimated from the signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdMode {
    /// Robust threshold from the median absolute deviation:
    /// `thr = k * MAD / 0.6745` (the Quiroga estimator of the noise σ).
    Mad,
    /// Threshold from the running standard deviation: `thr = k * std`.
    Std,
}

/// Robust scale factor relating the median absolute deviation of i.i.d.
/// Gaussian samples to their standard deviation: `σ ≈ MAD / 0.6745`. This is
/// the Quiroga (2004) estimator widely used for extracellular spike thresholds.
const MAD_TO_SIGMA: f32 = 0.6745;

/// Default length of the per-channel sliding window backing the MAD estimate.
/// Sized once at construction; never reallocated on the per-sample path.
pub const DEFAULT_MAD_WINDOW: u32 = 4096;

/// Configuration for a [`SpikeDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpikeDetectorConfig {
    /// Threshold multiplier `k` (typical: 4.0–5.0).
    pub k: f32,
    /// Noise-estimation mode (MAD or std).
    pub mode: ThresholdMode,
    /// Absolute refractory period in samples: after a spike's extremum is
    /// emitted, no new detection is started for this many samples. Measured
    /// from the extremum, so it spans the spike's own width plus a physiological
    /// dead time (~1–2 ms is typical). Prevents one biphasic spike — which stays
    /// past threshold for many samples — from emitting several events.
    pub refractory_samples: u32,
    /// Maximum number of samples to search forward from the initial threshold
    /// crossing for the local extremum (the spike peak/trough). The excursion is
    /// emitted at its extremum once the signal falls back below threshold or
    /// this window elapses, whichever comes first. Should comfortably cover one
    /// spike's main lobe (~0.5–1 ms). A value of `0` disables peak-picking
    /// (emit immediately on the crossing).
    pub peak_search_samples: u32,
    /// Detect on negative-going threshold crossings (the usual extracellular
    /// spike polarity). When `false`, detects on the absolute value.
    pub negative: bool,
    /// Number of warm-up samples used to seed each channel's noise estimate
    /// before detection is armed.
    pub calibration_samples: u32,
    /// Length of the sliding window (in samples) over which the running MAD is
    /// computed in [`ThresholdMode::Mad`]. Ignored for [`ThresholdMode::Std`].
    /// Allocated once per channel; the per-sample path never reallocates.
    pub mad_window: u32,
}

impl Default for SpikeDetectorConfig {
    fn default() -> Self {
        Self {
            k: 4.5,
            mode: ThresholdMode::Mad,
            // ~2.0 ms at 30 kHz: a physiological absolute refractory, measured
            // from the spike extremum. Long enough to span one biphasic spike
            // *and* the trailing band-pass ringing that would otherwise re-cross
            // threshold and double-count the same spike.
            refractory_samples: 60,
            // ~0.8 ms at 30 kHz: covers a spike's main negative lobe so the
            // emitted event lands on the true trough, not the first crossing.
            peak_search_samples: 24,
            negative: true,
            calibration_samples: 30_000,
            mad_window: DEFAULT_MAD_WINDOW,
        }
    }
}

/// A detected spike event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpikeEvent {
    /// Acquisition channel index.
    pub channel: u32,
    /// Absolute sample index (since stream start) of the threshold crossing.
    pub sample_index: u64,
    /// Common-timebase nanoseconds of the event, if the chunk was timestamped
    /// (`t_mono_ns` mapped); `0` if unmapped.
    pub t_mono_ns: u64,
    /// The detection feature (e.g. peak amplitude) at the event.
    pub feature: Feature,
}

/// A scalar feature extracted at a detected spike.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Feature {
    /// Peak (extremal) amplitude within the detection window, in the working
    /// buffer's units (filtered raw counts).
    pub peak_amplitude: f32,
}

/// Per-channel running detection state.
///
/// Holds both the Welford accumulators (for [`ThresholdMode::Std`]) and a fixed
/// sliding window plus a reusable scratch buffer (for [`ThresholdMode::Mad`]).
/// Both window and scratch are allocated once at construction and reused — the
/// per-sample path never allocates.
#[derive(Debug, Clone)]
struct ChannelState {
    /// Estimated noise σ (counts).
    sigma: f32,
    /// Welford running mean for the std estimator.
    mean: f32,
    /// Welford running M2 (sum of squared deviations).
    m2: f32,
    /// Samples observed so far (for calibration gating).
    count: u64,
    /// Absolute sample index of the last emitted spike + refractory; detection
    /// is suppressed while `global < refractory_until`. `0` until first spike.
    refractory_until: u64,
    /// Whether we are currently tracking an in-progress threshold excursion
    /// (between the initial crossing and the emit of its local extremum).
    tracking: bool,
    /// Most extreme (peak-picking) sample value seen so far in the current
    /// excursion: the most-negative value in `negative` mode, else the
    /// largest-magnitude value.
    track_extreme: f32,
    /// Absolute sample index of `track_extreme`.
    track_extreme_idx: u64,
    /// Absolute sample index at which the bounded peak-search window expires;
    /// the excursion is emitted no later than this even if it never falls back
    /// below threshold. Persists across chunk boundaries.
    track_deadline: u64,
    /// Fixed-capacity ring buffer of the most recent raw samples for the MAD
    /// estimate (empty/unused when in [`ThresholdMode::Std`]).
    window: Vec<f32>,
    /// Write cursor into `window` (wraps modulo `window.capacity()`).
    window_pos: usize,
    /// Number of valid entries in `window` (≤ its capacity).
    window_len: usize,
    /// Reusable scratch the size of `window`, used to compute the windowed
    /// median and the median absolute deviation without per-sample allocation.
    scratch: Vec<f32>,
}

impl ChannelState {
    fn new(mode: ThresholdMode, mad_window: u32) -> Self {
        let cap = match mode {
            ThresholdMode::Mad => (mad_window as usize).max(1),
            ThresholdMode::Std => 0,
        };
        Self {
            sigma: 0.0,
            mean: 0.0,
            m2: 0.0,
            count: 0,
            refractory_until: 0,
            tracking: false,
            track_extreme: 0.0,
            track_extreme_idx: 0,
            track_deadline: 0,
            window: Vec::with_capacity(cap),
            window_pos: 0,
            window_len: 0,
            scratch: Vec::with_capacity(cap),
        }
    }

    /// Resets all running estimates while retaining the backing allocations.
    fn clear(&mut self) {
        self.sigma = 0.0;
        self.mean = 0.0;
        self.m2 = 0.0;
        self.count = 0;
        self.refractory_until = 0;
        self.tracking = false;
        self.track_extreme = 0.0;
        self.track_extreme_idx = 0;
        self.track_deadline = 0;
        self.window.clear();
        self.window_pos = 0;
        self.window_len = 0;
    }

    /// Pushes one raw sample into the MAD sliding window (ring semantics).
    #[inline]
    fn push_window(&mut self, raw: f32) {
        let cap = self.window.capacity();
        if cap == 0 {
            return;
        }
        if self.window.len() < cap {
            self.window.push(raw);
        } else {
            self.window[self.window_pos] = raw;
        }
        self.window_pos = (self.window_pos + 1) % cap;
        self.window_len = self.window.len();
    }

    /// Computes the robust σ from the current window via
    /// `σ = median(|x - median(x)|) / 0.6745`. Uses the preallocated scratch
    /// buffer; no allocation. Returns `0.0` when the window is empty.
    fn mad_sigma(&mut self) -> f32 {
        let n = self.window_len;
        if n == 0 {
            return 0.0;
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.window[..n]);
        let med = median_in_place(&mut self.scratch);
        // Reuse scratch for absolute deviations.
        for v in self.scratch.iter_mut() {
            *v = (*v - med).abs();
        }
        let mad = median_in_place(&mut self.scratch);
        mad / MAD_TO_SIGMA
    }
}

/// Appends one [`SpikeEvent`] at absolute sample `global_idx` with peak value
/// `peak`. `base_index` is sample 0 of the current chunk and `chunk_t_mono_ns`
/// / `sample_period_ns` map the event to the common timebase (or `0` when
/// unmapped). Centralizing emit keeps the immediate-emit and peak-picked paths
/// identical.
#[allow(clippy::too_many_arguments)]
fn emit_spike(
    channel: u32,
    global_idx: u64,
    peak: f32,
    base_index: u64,
    chunk_t_mono_ns: u64,
    sample_period_ns: u64,
    out: &mut Vec<SpikeEvent>,
) {
    let t_mono_ns = if chunk_t_mono_ns != 0 {
        // Offset of this sample within the chunk × per-sample period. The
        // extremum can (rarely) sit in a previous chunk when an excursion spans
        // a boundary; `saturating_sub` keeps the math sound in that case.
        chunk_t_mono_ns + global_idx.saturating_sub(base_index) * sample_period_ns
    } else {
        0
    };
    out.push(SpikeEvent {
        channel,
        sample_index: global_idx,
        t_mono_ns,
        feature: Feature {
            peak_amplitude: peak,
        },
    });
}

/// Returns the median of `buf`, reordering it in place (no allocation). For an
/// even count, returns the lower-middle order statistic (a robust, deterministic
/// choice that avoids averaging two reordered slots).
fn median_in_place(buf: &mut [f32]) -> f32 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    let mid = (n - 1) / 2;
    select_nth(buf, mid);
    buf[mid]
}

/// In-place quickselect: partitions `buf` so that `buf[k]` holds the `k`-th
/// smallest element. `O(n)` average, no allocation. NaNs are treated as larger
/// than any real value (they sort to the end), which is safe for σ estimation.
fn select_nth(buf: &mut [f32], k: usize) {
    let mut lo = 0usize;
    let mut hi = buf.len();
    while hi - lo > 1 {
        // Median-of-three pivot for resilience against sorted input.
        let mid = lo + (hi - lo) / 2;
        let pivot = median3(buf[lo], buf[mid], buf[hi - 1]);
        // Hoare-style three-way partition around `pivot`.
        let mut lt = lo; // [lo, lt)  < pivot
        let mut i = lo; // [lt, i)   == pivot
        let mut gt = hi; // [gt, hi)  > pivot
        while i < gt {
            let v = buf[i];
            if less(v, pivot) {
                buf.swap(lt, i);
                lt += 1;
                i += 1;
            } else if less(pivot, v) {
                gt -= 1;
                buf.swap(i, gt);
            } else {
                i += 1;
            }
        }
        if k < lt {
            hi = lt;
        } else if k >= gt {
            lo = gt;
        } else {
            // k lands in the equal-to-pivot band; done.
            return;
        }
    }
}

/// Total order over `f32` with NaNs sorted last; `less(a, b)` is `a < b`.
#[inline]
fn less(a: f32, b: f32) -> bool {
    match a.partial_cmp(&b) {
        Some(core::cmp::Ordering::Less) => true,
        Some(_) => false,
        // a or b is NaN: treat NaN as greatest, so non-NaN < NaN.
        None => !a.is_nan() && b.is_nan(),
    }
}

/// Median of three values under the [`less`] order.
#[inline]
fn median3(a: f32, b: f32, c: f32) -> f32 {
    if less(a, b) {
        if less(b, c) {
            b
        } else if less(a, c) {
            c
        } else {
            a
        }
    } else if less(a, c) {
        a
    } else if less(b, c) {
        c
    } else {
        b
    }
}

/// Per-channel MAD/std threshold spike detector with a refractory period.
///
/// Driven one channel-major chunk at a time; per-channel noise estimates and
/// refractory windows persist across chunks. Detected events are appended to a
/// caller-supplied `Vec<SpikeEvent>` so the steady-state path allocates only if
/// that vector needs to grow.
#[derive(Debug, Clone)]
pub struct SpikeDetector {
    config: SpikeDetectorConfig,
    channels: Vec<ChannelState>,
    /// Absolute index of sample 0 of the next chunk (advances by `n_samples`).
    sample_cursor: u64,
}

impl SpikeDetector {
    /// Builds a detector for `n_channels` with the given config.
    #[must_use]
    pub fn new(n_channels: usize, config: SpikeDetectorConfig) -> Self {
        let channels = (0..n_channels)
            .map(|_| ChannelState::new(config.mode, config.mad_window))
            .collect();
        Self {
            config,
            channels,
            sample_cursor: 0,
        }
    }

    /// The configuration in effect.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &SpikeDetectorConfig {
        &self.config
    }

    /// Absolute index of the next sample to be processed.
    #[inline]
    #[must_use]
    pub fn sample_cursor(&self) -> u64 {
        self.sample_cursor
    }

    /// Resets all per-channel state and the sample cursor.
    pub fn reset(&mut self) {
        for c in &mut self.channels {
            c.clear();
        }
        self.sample_cursor = 0;
    }

    /// Processes one channel-major chunk (`data[c * n_samples + s]`), appending
    /// detected [`SpikeEvent`]s to `out`. `t_mono_ns` is the common-timebase
    /// timestamp of sample 0 of the chunk (or `0` if unmapped); per-event
    /// timestamps are derived by adding the per-sample period when available.
    ///
    /// Advances the internal sample cursor by `n_samples`.
    pub fn process_chunk(
        &mut self,
        data: &[f32],
        n_channels: usize,
        n_samples: usize,
        chunk_t_mono_ns: u64,
        sample_period_ns: u64,
        out: &mut Vec<SpikeEvent>,
    ) {
        let base_index = self.sample_cursor;
        let nch = n_channels.min(self.channels.len());
        for c in 0..nch {
            let ch_base = c * n_samples;
            let samples = &data[ch_base..ch_base + n_samples];
            self.detect_channel(
                c as u32,
                samples,
                base_index,
                chunk_t_mono_ns,
                sample_period_ns,
                out,
            );
        }
        self.sample_cursor = base_index + n_samples as u64;
    }

    /// Detects spikes on one channel's contiguous samples.
    fn detect_channel(
        &mut self,
        channel: u32,
        samples: &[f32],
        base_index: u64,
        chunk_t_mono_ns: u64,
        sample_period_ns: u64,
        out: &mut Vec<SpikeEvent>,
    ) {
        let cfg = self.config;
        // Refresh the (relatively expensive) windowed MAD at this cadence rather
        // than every sample; it changes slowly and the window is large.
        let mad_refresh = (cfg.mad_window as u64 / 8).max(1);
        let st = &mut self.channels[channel as usize];
        for (s, &raw) in samples.iter().enumerate() {
            st.count += 1;
            match cfg.mode {
                ThresholdMode::Std => {
                    // Welford streaming standard deviation.
                    let delta = raw - st.mean;
                    st.mean += delta / st.count as f32;
                    let delta2 = raw - st.mean;
                    st.m2 += delta * delta2;
                    if st.count >= 2 {
                        let var = st.m2 / (st.count as f32 - 1.0);
                        st.sigma = var.max(0.0).sqrt();
                    }
                }
                ThresholdMode::Mad => {
                    // True running MAD: push into the sliding window and
                    // recompute σ = MAD / 0.6745 on the refresh cadence. The MAD
                    // changes slowly and the window is large, so recomputing it
                    // every sample (e.g. throughout a long calibration) is pure
                    // wasted work; the cadence keeps it current cheaply. We force
                    // one extra recompute on the final calibration sample so σ is
                    // exactly current the moment detection arms, regardless of
                    // where the cadence lands.
                    st.push_window(raw);
                    let arming = st.count == cfg.calibration_samples as u64;
                    if st.count % mad_refresh == 0 || arming {
                        st.sigma = st.mad_sigma();
                    }
                }
            }

            let global = base_index + s as u64;
            if st.count < cfg.calibration_samples as u64 {
                continue;
            }

            let thr = cfg.k * st.sigma;
            let crossed = thr > 0.0
                && if cfg.negative {
                    raw <= -thr
                } else {
                    raw.abs() >= thr
                };
            // Peak-picking detection feature (more negative / larger magnitude
            // is "more extreme"), so we can pick the true extremum, not the
            // first crossing.
            let more_extreme = |a: f32, b: f32| {
                if cfg.negative {
                    a < b
                } else {
                    a.abs() > b.abs()
                }
            };

            if st.tracking {
                // We are inside an excursion: track the running extremum.
                if crossed && more_extreme(raw, st.track_extreme) {
                    st.track_extreme = raw;
                    st.track_extreme_idx = global;
                }
                // Emit once the signal falls back below threshold or the bounded
                // peak-search window elapses, whichever comes first.
                if !crossed || global >= st.track_deadline {
                    emit_spike(
                        channel,
                        st.track_extreme_idx,
                        st.track_extreme,
                        base_index,
                        chunk_t_mono_ns,
                        sample_period_ns,
                        out,
                    );
                    // Absolute refractory measured from the emitted extremum.
                    st.refractory_until = st.track_extreme_idx + cfg.refractory_samples as u64;
                    st.tracking = false;
                }
                continue;
            }

            if global < st.refractory_until {
                continue;
            }
            if crossed {
                // Begin tracking this excursion; the event is emitted at its
                // extremum (peak-picking) once the excursion ends.
                if cfg.peak_search_samples == 0 {
                    // Peak-picking disabled: emit immediately on the crossing.
                    emit_spike(
                        channel,
                        global,
                        raw,
                        base_index,
                        chunk_t_mono_ns,
                        sample_period_ns,
                        out,
                    );
                    st.refractory_until = global + cfg.refractory_samples as u64;
                } else {
                    st.tracking = true;
                    st.track_extreme = raw;
                    st.track_extreme_idx = global;
                    st.track_deadline = global + cfg.peak_search_samples as u64;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_negative_spike_after_calibration() {
        let cfg = SpikeDetectorConfig {
            k: 4.0,
            mode: ThresholdMode::Std,
            refractory_samples: 5,
            negative: true,
            peak_search_samples: 8,
            calibration_samples: 100,
            mad_window: 0,
        };
        let mut det = SpikeDetector::new(1, cfg);
        let mut out = Vec::new();

        // 200 samples of small noise, then a big negative deflection.
        let mut data = vec![0.0f32; 200];
        for (i, v) in data.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        data[150] = -50.0;
        det.process_chunk(&data, 1, 200, 0, 0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].sample_index, 150);
        assert!(out[0].feature.peak_amplitude < 0.0);
    }

    #[test]
    fn select_nth_and_median_match_sorted() {
        let mut data = vec![5.0f32, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0];
        // 9 elements; lower-middle index = (9-1)/2 = 4 → value 5.0 sorted.
        let m = median_in_place(&mut data);
        assert_eq!(m, 5.0);

        for k in 0..9usize {
            let mut d = vec![5.0f32, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0];
            select_nth(&mut d, k);
            // After selection, buf[k] is the k-th order statistic (1-indexed value k+1).
            assert_eq!(d[k], (k as f32) + 1.0);
        }
    }

    #[test]
    fn mad_sigma_matches_known_gaussian_scale() {
        // For the set {-2,-1,0,1,2}: median = 0, abs deviations = {2,1,0,1,2},
        // their median = 1, so MAD = 1 and σ = 1 / 0.6745 ≈ 1.4825.
        let mut st = ChannelState::new(ThresholdMode::Mad, 8);
        for v in [-2.0f32, -1.0, 0.0, 1.0, 2.0] {
            st.push_window(v);
        }
        let sigma = st.mad_sigma();
        assert!((sigma - 1.0 / MAD_TO_SIGMA).abs() < 1e-4, "sigma = {sigma}");
    }

    #[test]
    fn mad_mode_detects_spike_amid_noise() {
        // Deterministic pseudo-random small noise (range ~[-3,3]) plus one large
        // negative spike. MAD must reject the outlier from its scale estimate
        // and still flag the spike.
        let cfg = SpikeDetectorConfig {
            k: 5.0,
            mode: ThresholdMode::Mad,
            refractory_samples: 10,
            negative: true,
            peak_search_samples: 8,
            calibration_samples: 200,
            mad_window: 256,
        };
        let mut det = SpikeDetector::new(1, cfg);
        let mut out = Vec::new();

        let n = 600usize;
        let mut data = vec![0.0f32; n];
        let mut seed = 0x1234_5678u32;
        for v in data.iter_mut() {
            // xorshift → small bounded noise.
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *v = ((seed % 7) as f32) - 3.0; // {-3..3}
        }
        data[400] = -100.0; // unmistakable spike well past calibration
        det.process_chunk(&data, 1, n, 0, 0, &mut out);
        assert_eq!(out.len(), 1, "expected exactly one MAD-mode detection");
        assert_eq!(out[0].sample_index, 400);
        assert!(out[0].feature.peak_amplitude <= -100.0 + 1e-3);
    }

    #[test]
    fn mad_window_survives_chunk_boundaries() {
        // Drive the detector in two chunks; the sliding window and cursor must
        // carry across so the spike in the second chunk is detected at its
        // absolute sample index.
        let cfg = SpikeDetectorConfig {
            k: 5.0,
            mode: ThresholdMode::Mad,
            refractory_samples: 5,
            negative: true,
            peak_search_samples: 8,
            calibration_samples: 100,
            mad_window: 128,
        };
        let mut det = SpikeDetector::new(1, cfg);
        let mut out = Vec::new();
        // Non-degenerate bounded noise (range ~[-3,3]) so the MAD scale is > 0.
        let mut seed = 0x9E37_79B9u32;
        let noise = |seed: &mut u32| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            ((*seed % 7) as f32) - 3.0
        };
        let chunk: Vec<f32> = (0..150).map(|_| noise(&mut seed)).collect();
        det.process_chunk(&chunk, 1, chunk.len(), 0, 0, &mut out);
        assert!(out.is_empty(), "bounded noise must not trigger");
        let mut chunk2: Vec<f32> = (0..150).map(|_| noise(&mut seed)).collect();
        chunk2[20] = -40.0;
        det.process_chunk(&chunk2, 1, chunk2.len(), 0, 0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].sample_index, 150 + 20);
        assert_eq!(det.sample_cursor(), 300);
    }

    #[test]
    fn timestamp_uses_sample_period() {
        // With a mapped chunk timestamp + per-sample period, the event carries
        // the device-clock time of its own sample.
        let cfg = SpikeDetectorConfig {
            k: 4.0,
            mode: ThresholdMode::Std,
            refractory_samples: 5,
            negative: true,
            peak_search_samples: 8,
            calibration_samples: 50,
            mad_window: 0,
        };
        let mut det = SpikeDetector::new(1, cfg);
        let mut out = Vec::new();
        let mut data = vec![0.0f32; 120];
        for (i, v) in data.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 0.5 } else { -0.5 };
        }
        data[100] = -30.0;
        // chunk t0 = 1_000_000 ns, period = 1000 ns/sample (1 kHz).
        det.process_chunk(&data, 1, 120, 1_000_000, 1_000, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].t_mono_ns, 1_000_000 + 100 * 1_000);
    }

    #[test]
    fn refractory_suppresses_double_count() {
        let cfg = SpikeDetectorConfig {
            k: 4.0,
            mode: ThresholdMode::Std,
            refractory_samples: 10,
            negative: true,
            peak_search_samples: 8,
            calibration_samples: 50,
            mad_window: 0,
        };
        let mut det = SpikeDetector::new(1, cfg);
        let mut out = Vec::new();
        let mut data = vec![0.0f32; 120];
        for (i, v) in data.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 0.5 } else { -0.5 };
        }
        // Two crossings 3 samples apart — within refractory → one event.
        data[100] = -20.0;
        data[103] = -20.0;
        det.process_chunk(&data, 1, 120, 0, 0, &mut out);
        assert_eq!(out.len(), 1);
    }
}
