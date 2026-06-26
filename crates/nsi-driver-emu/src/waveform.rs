//! Deterministic signal sources for the synthetic generator.
//!
//! Everything here is `std`/`core` only — no `rand`, no external DSP. The PRNG
//! is a small splitmix64-style mixer and the sine uses `f64::sin` from `std`.
//! Determinism matters: the same `(seed, channel, sample_index)` always yields
//! the same value, so test runs are reproducible.
//!
//! The default waveform, [`Waveform::Extracellular`], models realistic
//! extracellular electrophysiology: a low-amplitude noisy baseline with sparse,
//! refractory-respecting biphasic spikes drawn from a small set of templates.
//! It is generated *statelessly* — the spike train is a function of
//! `(seed, channel, sample_index)` only — so the steady-state emit path holds no
//! per-sample state and allocates nothing, yet remains fully reproducible.

/// The shape of the synthetic signal emitted on each channel.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum Waveform {
    /// A pure sine at [`WaveformParams::frequency_hz`].
    Sine,
    /// Uniform white noise in `[-amplitude, +amplitude]`.
    Noise,
    /// Sine plus additive white noise (`amplitude` sine + `noise_amplitude` noise).
    SineWithNoise,
    /// A constant DC level equal to [`WaveformParams::amplitude`].
    Dc,
    /// Realistic extracellular activity: a low-amplitude noisy baseline plus a
    /// **sparse** spike train (renewal process with an absolute refractory
    /// period), where each spike is a biphasic waveform drawn from one of a
    /// small set of templates assigned per channel. This is the default and the
    /// shape a threshold detector / template sorter is meant to work on.
    #[default]
    Extracellular,
}

/// One biphasic spike template, in normalized full-scale units.
///
/// The shape is a classic extracellular action potential: a short, sharp
/// negative trough (the dominant feature a negative-going detector keys on)
/// followed by a broader, lower positive repolarization lobe.
#[derive(Debug, Clone, Copy)]
struct SpikeTemplate {
    /// Negative trough amplitude (normalized full-scale, a positive magnitude;
    /// applied with negative sign).
    trough: f64,
    /// Sample index of the trough within the template.
    trough_at: usize,
    /// Total template length in samples (at 30 kHz this is ~1–2 ms).
    len: usize,
    /// Width (std-dev, in samples) of the negative trough Gaussian.
    trough_width: f64,
    /// Width (std-dev, in samples) of the positive repolarization lobe.
    repol_width: f64,
    /// Positive repolarization amplitude as a fraction of `trough`.
    repol_frac: f64,
}

/// A small bank of distinct biphasic templates. Channels are assigned a template
/// deterministically from `(seed, channel)`, so a template sorter can recover a
/// handful of well-separated units. Widths/amplitudes are intentionally distinct.
///
/// Trough amplitudes are deliberately **realistic** relative to the default
/// noise floor (`WaveformParams::noise_amplitude = 0.01`): after the 300–6000 Hz
/// band-pass these troughs land at roughly 8–18× the filtered noise σ — a
/// genuine extracellular SNR — rather than near full scale. Near-full-scale
/// spikes are not just unrealistic; their band-pass *ringing* (a damped
/// oscillation trailing the main trough) is itself large enough to re-cross a
/// threshold detector and manufacture a second, spurious detection per spike.
/// Keeping the amplitudes physiological pushes that ringing safely below
/// threshold while leaving every template comfortably detectable.
const TEMPLATES: [SpikeTemplate; 4] = [
    // Narrow, larger-amplitude fast spike.
    SpikeTemplate {
        trough: 0.275,
        trough_at: 10,
        len: 45,
        trough_width: 3.0,
        repol_width: 7.0,
        repol_frac: 0.45,
    },
    // Medium width, medium amplitude.
    SpikeTemplate {
        trough: 0.20,
        trough_at: 13,
        len: 55,
        trough_width: 4.5,
        repol_width: 10.0,
        repol_frac: 0.55,
    },
    // Broad, lower amplitude.
    SpikeTemplate {
        trough: 0.15,
        trough_at: 16,
        len: 65,
        trough_width: 6.0,
        repol_width: 13.0,
        repol_frac: 0.65,
    },
    // Narrow, largest amplitude (an easy, high-SNR unit).
    SpikeTemplate {
        trough: 0.35,
        trough_at: 9,
        len: 40,
        trough_width: 2.5,
        repol_width: 6.0,
        repol_frac: 0.40,
    },
];

/// Parameters controlling the generated signal, in physical/normalized units.
///
/// Amplitudes are expressed in **normalized full-scale units** (`1.0` = the
/// dtype's positive full scale); the codec scales them to the target dtype.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveformParams {
    /// Which waveform to synthesize.
    pub waveform: Waveform,
    /// Fundamental frequency of the sine component, hertz (sine-family only).
    pub frequency_hz: f64,
    /// Sine / DC amplitude, normalized full-scale (`0.0..=1.0`).
    pub amplitude: f64,
    /// Additive-noise amplitude, normalized full-scale (`0.0..=1.0`). For
    /// [`Waveform::Extracellular`] this is the baseline noise level (the noise
    /// floor the spikes must rise above).
    pub noise_amplitude: f64,
    /// Per-channel phase offset, radians (channel `c` is offset by `c *
    /// channel_phase_step`), so channels are visibly distinct (sine-family only).
    pub channel_phase_step: f64,
    /// Mean spike rate per channel, **hertz**, for [`Waveform::Extracellular`].
    /// A realistic sparse cortical rate is a few Hz per channel.
    pub spike_rate_hz: f64,
    /// Absolute refractory period in **milliseconds** for
    /// [`Waveform::Extracellular`]: no two spikes on a channel occur within this
    /// window. ~1–2 ms is physiological.
    pub refractory_ms: f64,
    /// PRNG seed; fixes the noise sequence and the spike train for reproducibility.
    pub seed: u64,
}

impl Default for WaveformParams {
    fn default() -> Self {
        Self {
            waveform: Waveform::default(),
            frequency_hz: 10.0,
            amplitude: 0.5,
            // A modest baseline noise floor in normalized full-scale units.
            // With i16 full scale (32767), 0.01 ≈ ±330 counts of uniform noise
            // (σ ≈ 190 counts raw, ≈ 123 counts after the 300–6000 Hz band-pass).
            // The smallest spike trough (0.15 ≈ 4915 counts raw) sits well above
            // it — a realistic extracellular SNR, not a near-full-scale spike.
            noise_amplitude: 0.01,
            channel_phase_step: 0.1,
            spike_rate_hz: 8.0,
            // 2.0 ms absolute refractory: matches the DSP detector's default
            // refractory so the *generated* spacing is never tighter than a
            // single refractory detector can resolve.
            refractory_ms: 2.0,
            seed: 0x5EED_1234_ABCD_0001,
        }
    }
}

impl WaveformParams {
    /// Samples the waveform for `channel` at absolute sample index
    /// `sample_index` given `sample_rate_hz`, returning a normalized value
    /// (nominally in `[-1.0, 1.0]`; the codec clamps on conversion).
    #[must_use]
    pub fn sample(&self, channel: u32, sample_index: u64, sample_rate_hz: f64) -> f64 {
        match self.waveform {
            Waveform::Sine => {
                let phase = self.channel_phase_step * channel as f64;
                self.amplitude * sine(self.frequency_hz, sample_index, sample_rate_hz, phase)
            }
            Waveform::Dc => self.amplitude,
            Waveform::Noise => self.noise_amplitude * self.noise(channel, sample_index),
            Waveform::SineWithNoise => {
                let phase = self.channel_phase_step * channel as f64;
                self.amplitude * sine(self.frequency_hz, sample_index, sample_rate_hz, phase)
                    + self.noise_amplitude * self.noise(channel, sample_index)
            }
            Waveform::Extracellular => self.extracellular(channel, sample_index, sample_rate_hz),
        }
    }

    /// Realistic extracellular sample: baseline noise + sparse biphasic spikes.
    fn extracellular(&self, channel: u32, sample_index: u64, sample_rate_hz: f64) -> f64 {
        let baseline = self.noise_amplitude * self.noise(channel, sample_index);
        let spike = self.spike_contribution(channel, sample_index, sample_rate_hz);
        baseline + spike
    }

    /// Sum of any template lobes that overlap `sample_index` on this channel.
    ///
    /// Statelessly models a renewal process with an absolute refractory period:
    /// time is bucketed into fixed `slot_len`-sample slots (slot length = the
    /// refractory period), and each slot independently fires with probability
    /// `p = rate * refractory` derived from a hash of `(seed, channel, slot)`.
    /// Because at most one spike occurs per slot and slots are exactly one
    /// refractory period long, no two spikes ever fall within the refractory
    /// window. A spike's onset is jittered within its slot; we then look back a
    /// few slots so a spike whose template tail reaches the current sample still
    /// contributes. Allocation-free and a pure function of the inputs.
    fn spike_contribution(&self, channel: u32, sample_index: u64, sample_rate_hz: f64) -> f64 {
        if sample_rate_hz <= 0.0 || self.spike_rate_hz <= 0.0 {
            return 0.0;
        }
        let refractory_samples = (self.refractory_ms * 1e-3 * sample_rate_hz).max(1.0);
        let slot_len = refractory_samples.ceil() as u64;
        if slot_len == 0 {
            return 0.0;
        }
        // Per-slot firing probability so the mean rate matches `spike_rate_hz`:
        // expected spikes/s = p / (slot_len / fs) = p * fs / slot_len.
        let p = (self.spike_rate_hz * slot_len as f64 / sample_rate_hz).clamp(0.0, 1.0);

        let template = &TEMPLATES[(self.template_index(channel)) % TEMPLATES.len()];
        // Longest possible reach-back: a spike onset in an earlier slot whose
        // template still covers `sample_index`. Cover the template length plus
        // one slot of onset jitter.
        let lookback_slots = (template.len as u64 / slot_len) + 2;

        let cur_slot = sample_index / slot_len;
        let mut acc = 0.0;
        let mut back = 0u64;
        while back <= lookback_slots {
            // Saturating so the very first slots don't underflow.
            let slot = cur_slot.wrapping_sub(back);
            if back > cur_slot {
                break;
            }
            let h = self.slot_hash(channel, slot);
            // Low 32 bits → fire decision; high bits → onset jitter.
            let fire_unit = (h & 0xFFFF_FFFF) as f64 / (1u64 << 32) as f64; // [0,1)
            if fire_unit < p {
                // Onset jittered uniformly within the slot.
                let jitter_unit = ((h >> 32) & 0xFFFF_FFFF) as f64 / (1u64 << 32) as f64;
                let onset = slot * slot_len + (jitter_unit * slot_len as f64) as u64;
                if sample_index >= onset {
                    let rel = (sample_index - onset) as usize;
                    if rel < template.len {
                        acc += template_value(template, rel);
                    }
                }
            }
            back += 1;
        }
        acc
    }

    /// Counts the number of spikes the renewal process actually injects on
    /// `channel` whose onset falls in `[0, n_samples)` at `sample_rate_hz`.
    ///
    /// This is ground truth for the synthetic spike train — it walks the same
    /// per-slot firing decisions used by
    /// [`spike_contribution`](Self::spike_contribution), so it is exact (not a
    /// statistical estimate). Intended for instrumentation and for verifying a
    /// downstream spike detector's accuracy against the known emitted rate.
    #[must_use]
    pub fn true_spike_count(&self, channel: u32, n_samples: u64, sample_rate_hz: f64) -> usize {
        if sample_rate_hz <= 0.0 || self.spike_rate_hz <= 0.0 || n_samples == 0 {
            return 0;
        }
        let refractory_samples = (self.refractory_ms * 1e-3 * sample_rate_hz).max(1.0);
        let slot_len = refractory_samples.ceil() as u64;
        if slot_len == 0 {
            return 0;
        }
        let p = (self.spike_rate_hz * slot_len as f64 / sample_rate_hz).clamp(0.0, 1.0);
        let last_slot = (n_samples - 1) / slot_len;
        let mut count = 0usize;
        for slot in 0..=last_slot {
            let h = self.slot_hash(channel, slot);
            let fire_unit = (h & 0xFFFF_FFFF) as f64 / (1u64 << 32) as f64;
            if fire_unit < p {
                let jitter_unit = ((h >> 32) & 0xFFFF_FFFF) as f64 / (1u64 << 32) as f64;
                let onset = slot * slot_len + (jitter_unit * slot_len as f64) as u64;
                if onset < n_samples {
                    count += 1;
                }
            }
        }
        count
    }

    /// Deterministic template assignment for a channel (one of [`TEMPLATES`]).
    /// Stable under seed so a sorter sees a fixed unit→channel mapping.
    fn template_index(&self, channel: u32) -> usize {
        let mut z = self
            .seed
            .wrapping_add(0xA0761D6478BD642F)
            .wrapping_add((channel as u64).wrapping_mul(0xE703_7ED1_A0B4_28DB));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 27;
        (z % TEMPLATES.len() as u64) as usize
    }

    /// Deterministic 64-bit hash for `(seed, channel, slot)` used to decide
    /// whether a channel fires in a given refractory-length slot and to jitter
    /// the onset. splitmix64-style mixing.
    fn slot_hash(&self, channel: u32, slot: u64) -> u64 {
        let mut z = self
            .seed
            .wrapping_add(0x1234_5678_9ABC_DEF0)
            .wrapping_add((channel as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(slot.wrapping_mul(0xD1B5_4A32_D192_ED03));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Deterministic white noise in `[-1.0, 1.0]` for `(channel, sample_index)`.
    fn noise(&self, channel: u32, sample_index: u64) -> f64 {
        // Mix the seed with the coordinates so each (ch, idx) is independent yet
        // reproducible. splitmix64 finalizer.
        let mut z = self
            .seed
            .wrapping_add((channel as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(sample_index.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Map u64 → [-1.0, 1.0). 53 bits of mantissa precision.
        let unit = (z >> 11) as f64 / (1u64 << 53) as f64; // [0, 1)
        unit * 2.0 - 1.0
    }
}

/// Evaluates the sine component for the sine-family waveforms.
#[inline]
fn sine(frequency_hz: f64, sample_index: u64, sample_rate_hz: f64, phase: f64) -> f64 {
    let t = if sample_rate_hz > 0.0 {
        sample_index as f64 / sample_rate_hz
    } else {
        0.0
    };
    (core::f64::consts::TAU * frequency_hz * t + phase).sin()
}

/// Value of a biphasic template at relative sample `rel` (`0..template.len`):
/// a negative Gaussian trough plus a delayed, broader positive lobe.
#[inline]
fn template_value(t: &SpikeTemplate, rel: usize) -> f64 {
    let x = rel as f64;
    let trough = -t.trough * gaussian(x - t.trough_at as f64, t.trough_width);
    // The positive repolarization lobe peaks after the trough.
    let repol_at = t.trough_at as f64 + 2.0 * t.trough_width;
    let repol = t.trough * t.repol_frac * gaussian(x - repol_at, t.repol_width);
    trough + repol
}

/// Unit-height Gaussian `exp(-d^2 / (2 sigma^2))`.
#[inline]
fn gaussian(d: f64, sigma: f64) -> f64 {
    let s = sigma.max(1e-6);
    (-(d * d) / (2.0 * s * s)).exp()
}
