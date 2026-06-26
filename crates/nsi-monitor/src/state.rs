//! [`MonitorState`] — the bounded, rolling snapshot the dashboard renders.
//!
//! This is a plain, owned value type with no concurrency: the live monitor
//! ([`crate::sink::MonitorSink`]) keeps the authoritative copy behind a small
//! mutex and hands out clones of it. It serialises to / parses from JSON via the
//! hand-rolled [`nsi_store::json`] emitter so the wire format never depends on an
//! external crate and round-trips in tests.

use std::collections::BTreeMap;

use nsi_store::json::{object, Json};

/// Maximum number of channels whose decimated waveform is tracked for the scope.
pub const MAX_SCOPE_CHANNELS: usize = 8;

/// Number of decimated points kept per scope channel (≈ last 2 s decimated).
pub const WAVEFORM_POINTS: usize = 512;

/// Maximum number of recent spikes kept in the raster ring (≈ last 2 s).
pub const RASTER_CAPACITY: usize = 4096;

/// One channel's decimated recent waveform for the multi-channel scope.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveformTrace {
    /// The acquisition channel this trace belongs to.
    pub channel: u32,
    /// Decimated recent samples (oldest first), filtered/CAR'd working-buffer
    /// units. Up to [`WAVEFORM_POINTS`] long.
    pub samples: Vec<f32>,
}

/// One spike in the raster ring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterSpike {
    /// Channel the spike was detected on.
    pub channel: u32,
    /// Sorted-unit id if a sorter is wired, else `-1` (unsorted).
    pub unit_id: i32,
    /// Common-timebase nanoseconds of the spike (`0` if unmapped).
    pub t_mono_ns: u64,
}

/// A bounded, rolling snapshot of the live monitor.
///
/// Every field is bounded in size so the steady-state footprint is constant: the
/// scope keeps up to [`MAX_SCOPE_CHANNELS`] traces of [`WAVEFORM_POINTS`] points,
/// the raster keeps up to [`RASTER_CAPACITY`] recent spikes, and the firing-rate
/// map keeps one entry per selected channel.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MonitorState {
    /// Total frames delivered to the sink since start.
    pub frames_total: u64,
    /// Total samples-per-channel delivered since start.
    pub samples_total: u64,
    /// Total spikes detected since start.
    pub spikes_total: u64,
    /// Stream sample rate (Hz), `0` if unknown.
    pub sample_rate_hz: f64,
    /// Channel count of the stream.
    pub n_channels: u32,
    /// Frames per second over the recent window.
    pub frames_per_s: f64,
    /// Megabytes per second of payload over the recent window.
    pub mb_per_s: f64,
    /// Median (p50) per-frame delivery interval, nanoseconds.
    pub jitter_p50_ns: u64,
    /// 99th-percentile per-frame delivery interval, nanoseconds.
    pub jitter_p99_ns: u64,
    /// Number of sorted units (0 if no sorter is wired).
    pub unit_count: u32,
    /// Number of closed-loop stimulations issued (0 if no loop is wired).
    pub stim_count: u64,
    /// Per-channel firing rate (Hz) over the recent window, keyed by channel.
    pub firing_rate_hz: BTreeMap<u32, f64>,
    /// Decimated recent waveform per selected channel (the scope).
    pub waveforms: Vec<WaveformTrace>,
    /// Recent spikes for the raster (oldest first).
    pub raster: Vec<RasterSpike>,
}

impl MonitorState {
    /// Serialises this snapshot to a [`Json`] value (reusing the `nsi-store`
    /// emitter). The dashboard's JS consumes exactly these keys.
    #[must_use]
    pub fn to_json(&self) -> Json {
        let waveforms = self
            .waveforms
            .iter()
            .map(|w| {
                object([
                    ("channel", Json::Int(w.channel as i64)),
                    (
                        "samples",
                        Json::Array(w.samples.iter().map(|&s| Json::Float(s as f64)).collect()),
                    ),
                ])
            })
            .collect();
        let raster = self
            .raster
            .iter()
            .map(|s| {
                object([
                    ("channel", Json::Int(s.channel as i64)),
                    ("unit_id", Json::Int(s.unit_id as i64)),
                    ("t_mono_ns", Json::Int(s.t_mono_ns as i64)),
                ])
            })
            .collect();
        let mut rates = BTreeMap::new();
        for (ch, hz) in &self.firing_rate_hz {
            rates.insert(ch.to_string(), Json::Float(*hz));
        }
        object([
            ("frames_total", Json::Int(self.frames_total as i64)),
            ("samples_total", Json::Int(self.samples_total as i64)),
            ("spikes_total", Json::Int(self.spikes_total as i64)),
            ("sample_rate_hz", Json::Float(self.sample_rate_hz)),
            ("n_channels", Json::Int(self.n_channels as i64)),
            ("frames_per_s", Json::Float(self.frames_per_s)),
            ("mb_per_s", Json::Float(self.mb_per_s)),
            ("jitter_p50_ns", Json::Int(self.jitter_p50_ns as i64)),
            ("jitter_p99_ns", Json::Int(self.jitter_p99_ns as i64)),
            ("unit_count", Json::Int(self.unit_count as i64)),
            ("stim_count", Json::Int(self.stim_count as i64)),
            ("firing_rate_hz", Json::Object(rates)),
            ("waveforms", Json::Array(waveforms)),
            ("raster", Json::Array(raster)),
        ])
    }

    /// Compact JSON string form of the snapshot.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        self.to_json().to_string()
    }

    /// Parses a snapshot from a [`Json`] value (the inverse of [`to_json`]).
    /// Missing or mistyped fields fall back to their defaults so partial input
    /// never panics. Returns `None` only if the value is not an object.
    ///
    /// [`to_json`]: MonitorState::to_json
    #[must_use]
    pub fn from_json(j: &Json) -> Option<Self> {
        if !matches!(j, Json::Object(_)) {
            return None;
        }
        let mut s = MonitorState {
            frames_total: get_u64(j, "frames_total"),
            samples_total: get_u64(j, "samples_total"),
            spikes_total: get_u64(j, "spikes_total"),
            sample_rate_hz: get_f64(j, "sample_rate_hz"),
            n_channels: get_u64(j, "n_channels") as u32,
            frames_per_s: get_f64(j, "frames_per_s"),
            mb_per_s: get_f64(j, "mb_per_s"),
            jitter_p50_ns: get_u64(j, "jitter_p50_ns"),
            jitter_p99_ns: get_u64(j, "jitter_p99_ns"),
            unit_count: get_u64(j, "unit_count") as u32,
            stim_count: get_u64(j, "stim_count"),
            ..MonitorState::default()
        };
        if let Some(Json::Object(m)) = j.get("firing_rate_hz") {
            for (k, v) in m {
                if let (Ok(ch), Some(hz)) = (k.parse::<u32>(), v.as_f64()) {
                    s.firing_rate_hz.insert(ch, hz);
                }
            }
        }
        if let Some(arr) = j.get("waveforms").and_then(Json::as_array) {
            for w in arr {
                let channel = get_u64(w, "channel") as u32;
                let samples = w
                    .get("samples")
                    .and_then(Json::as_array)
                    .map(|a| a.iter().filter_map(|v| v.as_f64().map(|f| f as f32)).collect())
                    .unwrap_or_default();
                s.waveforms.push(WaveformTrace { channel, samples });
            }
        }
        if let Some(arr) = j.get("raster").and_then(Json::as_array) {
            for r in arr {
                s.raster.push(RasterSpike {
                    channel: get_u64(r, "channel") as u32,
                    unit_id: get_i64(r, "unit_id") as i32,
                    t_mono_ns: get_u64(r, "t_mono_ns"),
                });
            }
        }
        Some(s)
    }

    /// Parses a snapshot from a JSON string.
    #[must_use]
    pub fn parse(input: &str) -> Option<Self> {
        Json::parse(input).as_ref().and_then(Self::from_json)
    }
}

fn get_i64(j: &Json, key: &str) -> i64 {
    j.get(key).and_then(Json::as_i64).unwrap_or(0)
}

fn get_u64(j: &Json, key: &str) -> u64 {
    let v = get_i64(j, key);
    if v < 0 {
        0
    } else {
        v as u64
    }
}

fn get_f64(j: &Json, key: &str) -> f64 {
    j.get(key).and_then(Json::as_f64).unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Aggregation helpers — pure, allocation-disciplined building blocks the live
// sink composes. Kept here (and unit-tested here) so the aggregation logic is
// testable in isolation from the threading + HTTP machinery.
// ---------------------------------------------------------------------------

/// A fixed-capacity ring of `f32` decimation accumulators producing a decimated
/// waveform: it folds incoming samples by averaging `decim` consecutive samples
/// into one output point, keeping the most recent [`WAVEFORM_POINTS`] points.
#[derive(Debug, Clone)]
pub(crate) struct DecimRing {
    /// Output points (most recent last); bounded to [`WAVEFORM_POINTS`].
    points: Vec<f32>,
    /// Running sum of the in-progress decimation bucket.
    acc: f64,
    /// Count of samples folded into the current bucket.
    acc_n: u32,
    /// Number of input samples per output point.
    decim: u32,
}

impl DecimRing {
    pub(crate) fn new(decim: u32) -> Self {
        Self {
            points: Vec::with_capacity(WAVEFORM_POINTS),
            acc: 0.0,
            acc_n: 0,
            decim: decim.max(1),
        }
    }

    /// Folds one sample into the ring, emitting (and storing) a decimated point
    /// every `decim` samples.
    pub(crate) fn push(&mut self, v: f32) {
        self.acc += v as f64;
        self.acc_n += 1;
        if self.acc_n >= self.decim {
            let mean = (self.acc / self.acc_n as f64) as f32;
            if self.points.len() == WAVEFORM_POINTS {
                self.points.remove(0);
            }
            self.points.push(mean);
            self.acc = 0.0;
            self.acc_n = 0;
        }
    }

    /// The current decimated points (oldest first).
    pub(crate) fn points(&self) -> &[f32] {
        &self.points
    }
}

/// Returns the value at the given percentile (`0.0..=1.0`) of `data`, computed
/// by sorting a scratch copy. Returns `0` for empty input. Used for the
/// per-frame delivery-interval jitter percentiles.
#[must_use]
pub(crate) fn percentile_ns(data: &[u64], q: f64) -> u64 {
    if data.is_empty() {
        return 0;
    }
    let mut v: Vec<u64> = data.to_vec();
    v.sort_unstable();
    let idx = ((v.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    v[idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trips() {
        let mut s = MonitorState {
            frames_total: 1234,
            samples_total: 9_000_000,
            spikes_total: 77,
            sample_rate_hz: 30_000.0,
            n_channels: 8,
            frames_per_s: 29.3,
            mb_per_s: 1.875,
            jitter_p50_ns: 1_000_000,
            jitter_p99_ns: 5_000_000,
            unit_count: 3,
            stim_count: 12,
            ..MonitorState::default()
        };
        s.firing_rate_hz.insert(0, 12.5);
        s.firing_rate_hz.insert(3, 4.0);
        s.waveforms.push(WaveformTrace {
            channel: 0,
            samples: vec![0.0, 1.5, -2.25, 3.125],
        });
        s.raster.push(RasterSpike {
            channel: 3,
            unit_id: 1,
            t_mono_ns: 42_000_000,
        });
        s.raster.push(RasterSpike {
            channel: 0,
            unit_id: -1,
            t_mono_ns: 43_000_000,
        });

        let text = s.to_json_string();
        // Well-formed: re-parses with the nsi-store parser.
        assert!(Json::parse(&text).is_some(), "snapshot is not valid JSON");
        let back = MonitorState::parse(&text).expect("round-trip parse");
        assert_eq!(back, s);
    }

    #[test]
    fn from_json_rejects_non_object() {
        assert!(MonitorState::from_json(&Json::Int(3)).is_none());
        assert!(MonitorState::from_json(&Json::Array(vec![])).is_none());
    }

    #[test]
    fn from_json_tolerates_missing_fields() {
        let j = object([("frames_total", Json::Int(5))]);
        let s = MonitorState::from_json(&j).unwrap();
        assert_eq!(s.frames_total, 5);
        assert_eq!(s.spikes_total, 0);
        assert!(s.waveforms.is_empty());
    }

    #[test]
    fn decim_ring_averages_and_wraps() {
        // decim = 2: every two samples produce one averaged point.
        let mut r = DecimRing::new(2);
        for v in [2.0f32, 4.0, 10.0, 20.0] {
            r.push(v);
        }
        assert_eq!(r.points(), &[3.0, 15.0]);

        // Wrap: push enough to exceed WAVEFORM_POINTS and confirm the ring is
        // capped and keeps the most recent points.
        let mut r = DecimRing::new(1);
        for i in 0..(WAVEFORM_POINTS as i32 + 10) {
            r.push(i as f32);
        }
        assert_eq!(r.points().len(), WAVEFORM_POINTS);
        // Oldest retained point is sample index 10 (first 10 evicted).
        assert_eq!(r.points()[0], 10.0);
        assert_eq!(*r.points().last().unwrap(), (WAVEFORM_POINTS as i32 + 9) as f32);
    }

    #[test]
    fn percentile_basic() {
        let data: Vec<u64> = (1..=100).collect();
        // index = round((100-1) * 0.5) = round(49.5) = 50 -> value 51.
        assert_eq!(percentile_ns(&data, 0.5), 51);
        // index = round(99 * 0.99) = round(98.01) = 98 -> value 99.
        assert_eq!(percentile_ns(&data, 0.99), 99);
        assert_eq!(percentile_ns(&[], 0.5), 0);
        assert_eq!(percentile_ns(&[7], 0.99), 7);
    }
}
