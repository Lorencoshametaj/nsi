//! The streaming [`Sorter`] and the two-pass [`batch_sort`] entry point.
//!
//! Both consume the [`SpikeEvent`](nsi_dsp::SpikeEvent)s produced by
//! [`nsi_dsp`]'s detector together with the band-pass/CAR'd working buffer the
//! detector ran on, and produce a [`Sorting`].
//!
//! ## Streaming
//!
//! [`Sorter::push_chunk`] is called once per processed chunk, *before*
//! [`Sorter::assign_spikes`] for that chunk's detected spikes: the first feeds
//! the chunk into the [`SnippetExtractor`]'s history ring, the second extracts a
//! snippet per spike and runs the [`OnlineMatcher`]. This mirrors the DSP loop
//! ([`nsi_dsp::Pipeline::process_frame`] fills the working buffer and appends
//! spikes for the same chunk). The per-spike path reuses one scratch snippet —
//! allocation-disciplined once warmed.
//!
//! ## Batch
//!
//! [`batch_sort`] is a higher-quality two-pass offline sort: pass 1 streams all
//! chunks through an online matcher to **learn** templates (discovering the unit
//! count and seeding each template); pass 2 freezes those templates and
//! **relabels** every snippet against them so the assignment is independent of
//! arrival order. Both passes reuse the same [`OnlineMatcher`] code.

use nsi_dsp::SpikeEvent;

use crate::matcher::{MatchOutcome, OnlineMatcher, SorterConfig};
use crate::result::{Sorting, Unit};
use crate::snippet::{Snippet, SnippetExtractor, SnippetWindow};

/// A streaming spike sorter: snippet extraction + online template matching,
/// accumulating a per-unit spike train as chunks arrive.
pub struct Sorter {
    extractor: SnippetExtractor,
    matcher: OnlineMatcher,
    /// Reusable scratch snippet (sized once); refilled per spike.
    scratch: Snippet,
    sampling_frequency: f64,
    /// Per-unit accumulated spike trains, indexed by dense unit id.
    units: Vec<Unit>,
    n_samples_seen: u64,
}

impl Sorter {
    /// Builds a streaming sorter.
    ///
    /// `n_channels` is the stream channel count; `window` is the snippet window
    /// around each peak; `neighbours` is how many adjacent channels to capture
    /// on each side of the detection channel; `max_chunk` is the largest chunk
    /// (samples/channel) that will be pushed; `cfg` configures the matcher;
    /// `sampling_frequency` is recorded into the produced [`Sorting`].
    #[must_use]
    pub fn new(
        n_channels: usize,
        window: SnippetWindow,
        neighbours: usize,
        max_chunk: usize,
        cfg: SorterConfig,
        sampling_frequency: f64,
    ) -> Self {
        let extractor = SnippetExtractor::new(n_channels, window, neighbours, max_chunk);
        let template_len = extractor.snippet_channels() * window.len();
        let scratch = Snippet::zeros(extractor.snippet_channels(), window.len());
        let units = (0..cfg.max_units.max(1)).map(|i| Unit::new(i as u32)).collect();
        Self {
            extractor,
            matcher: OnlineMatcher::new(cfg, template_len),
            scratch,
            sampling_frequency,
            units,
            n_samples_seen: 0,
        }
    }

    /// Number of live units discovered so far.
    #[inline]
    #[must_use]
    pub fn n_units(&self) -> usize {
        self.matcher.n_units()
    }

    /// Feeds one channel-major chunk (the post-filter/CAR working buffer) into
    /// the snippet history. `base_index` is the absolute sample index of column
    /// 0 (i.e. the detector's sample cursor before this chunk).
    pub fn push_chunk(&mut self, data: &[f32], n_samples: usize, base_index: u64) {
        self.extractor.push_chunk(data, n_samples, base_index);
        self.n_samples_seen = self.n_samples_seen.max(base_index + n_samples as u64);
    }

    /// Assigns each spike in `spikes` (detected on the most recent chunks) to a
    /// unit, extending that unit's train. Call after [`push_chunk`](Self::push_chunk)
    /// for the chunk the spikes belong to.
    ///
    /// Reuses the internal scratch snippet — no per-spike allocation once warm
    /// (the per-unit train vectors grow as spikes accumulate, which is expected
    /// of an accumulating result).
    pub fn assign_spikes(&mut self, spikes: &[SpikeEvent]) {
        for ev in spikes {
            self.extractor
                .fill_snippet(ev.channel as usize, ev.sample_index, &mut self.scratch);
            match self.matcher.assign(&self.scratch, ev.sample_index) {
                MatchOutcome::Matched { unit, .. } | MatchOutcome::Spawned { unit } => {
                    self.units[unit].push(ev.sample_index, ev.t_mono_ns);
                }
                MatchOutcome::Rejected => {}
            }
        }
    }

    /// Finalises the accumulated trains into a compacted [`Sorting`] (empty
    /// units dropped, ids renumbered densely).
    #[must_use]
    pub fn finish(self) -> Sorting {
        let mut sorting = Sorting::new(self.sampling_frequency, self.n_samples_seen);
        sorting.units = self.units;
        sorting.compact()
    }
}

/// One chunk of a recording for the [`batch_sort`] two-pass offline sorter: the
/// channel-major working buffer, its absolute base sample index, and the spikes
/// the detector found in it.
pub struct BatchChunk<'a> {
    /// Channel-major post-filter/CAR samples (`data[c * n_samples + s]`).
    pub data: &'a [f32],
    /// Samples-per-channel in this chunk.
    pub n_samples: usize,
    /// Absolute sample index of column 0.
    pub base_index: u64,
    /// Spikes detected in this chunk (their `sample_index` is absolute).
    pub spikes: &'a [SpikeEvent],
}

/// A snippet captured for the batch second pass, paired with its event.
struct StoredSnippet {
    data: Vec<f32>,
    channel: u32,
    sample_index: u64,
    t_mono_ns: u64,
}

/// Two-pass offline sort over a whole recording for higher quality.
///
/// Pass 1 streams every chunk through an online matcher to learn the templates
/// (which fixes the unit count). Pass 2 re-scores every captured snippet against
/// the now-stable templates with **matching disabled for spawning** (the unit
/// set is frozen), so assignments are independent of arrival order. Returns the
/// compacted [`Sorting`].
///
/// `chunks` must be supplied in ascending `base_index` order. Reuses
/// [`OnlineMatcher`] for both passes.
#[must_use]
pub fn batch_sort(
    n_channels: usize,
    window: SnippetWindow,
    neighbours: usize,
    max_chunk: usize,
    cfg: SorterConfig,
    sampling_frequency: f64,
    chunks: &[BatchChunk<'_>],
) -> Sorting {
    let mut extractor = SnippetExtractor::new(n_channels, window, neighbours, max_chunk);
    let snippet_channels = extractor.snippet_channels();
    let template_len = snippet_channels * window.len();
    let mut scratch = Snippet::zeros(snippet_channels, window.len());

    // ---- Pass 1: collect snippets + learn templates ----------------------
    let mut learner = OnlineMatcher::new(cfg, template_len);
    let mut n_samples_seen = 0u64;
    // Estimate the snippet count to size the store once.
    let est: usize = chunks.iter().map(|c| c.spikes.len()).sum();
    let mut stored: Vec<StoredSnippet> = Vec::with_capacity(est);
    for chunk in chunks {
        extractor.push_chunk(chunk.data, chunk.n_samples, chunk.base_index);
        n_samples_seen = n_samples_seen.max(chunk.base_index + chunk.n_samples as u64);
        for ev in chunk.spikes {
            extractor.fill_snippet(ev.channel as usize, ev.sample_index, &mut scratch);
            learner.assign(&scratch, ev.sample_index);
            stored.push(StoredSnippet {
                data: scratch.data.clone(),
                channel: ev.channel,
                sample_index: ev.sample_index,
                t_mono_ns: ev.t_mono_ns,
            });
        }
    }

    // ---- Pass 2: relabel against the frozen templates --------------------
    // Reuse a fresh matcher seeded with pass-1 templates: copy them in by
    // assigning each template once would re-learn; instead we build a matcher
    // whose units are exactly pass 1's templates and disable spawning by
    // forcing the table full. We achieve "frozen" relabel by setting
    // max_units to the learned count and a 0 learn-rate so templates do not
    // drift, and clearing refractory so order does not matter.
    let learned = learner.n_units().max(1);
    let mut relabel_cfg = cfg;
    relabel_cfg.max_units = learned;
    relabel_cfg.learn_rate = 0.0;
    relabel_cfg.refractory_samples = 0;
    let mut relabeler = OnlineMatcher::new(relabel_cfg, template_len);

    // Seed the relabeler's templates from pass 1 by re-presenting each learned
    // template once (a template is its own unit vector, so it spawns cleanly and
    // does not drift at learn_rate 0).
    for u in 0..learner.n_units() {
        if let Some(t) = learner.template(u) {
            let seed = Snippet {
                data: t.to_vec(),
                n_channels: snippet_channels,
                window_len: window.len(),
            };
            relabeler.assign(&seed, 0);
        }
    }

    let mut units: Vec<Unit> = (0..learned).map(|i| Unit::new(i as u32)).collect();
    for s in &stored {
        let snip = Snippet {
            data: s.data.clone(),
            n_channels: snippet_channels,
            window_len: window.len(),
        };
        let _ = s.channel; // channel retained for diagnostics / future per-channel templates
        match relabeler.assign(&snip, s.sample_index) {
            MatchOutcome::Matched { unit, .. } | MatchOutcome::Spawned { unit } => {
                units[unit].push(s.sample_index, s.t_mono_ns);
            }
            MatchOutcome::Rejected => {}
        }
    }
    // Spike trains must be ascending per unit (stored is already in time order).
    let mut sorting = Sorting::new(sampling_frequency, n_samples_seen);
    sorting.units = units;
    sorting.compact()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_dsp::detect::Feature;

    /// Builds a SpikeEvent with the minimal fields the sorter reads.
    fn ev(channel: u32, sample_index: u64) -> SpikeEvent {
        SpikeEvent {
            channel,
            sample_index,
            t_mono_ns: sample_index * 1000,
            feature: Feature {
                peak_amplitude: -1.0,
            },
        }
    }

    /// A single-channel chunk holding two distinct spike SHAPES at given peaks.
    /// shape A = a sharp negative biphasic; shape B = a broad positive bump.
    fn make_chunk(n: usize, events: &[(usize, u8)]) -> Vec<f32> {
        let mut data = vec![0.0f32; n];
        for &(peak, kind) in events {
            // Write a small templated waveform centred on `peak`.
            let a = [0.0, -0.3, -1.0, -0.6, 0.2, 0.1]; // shape A
            let b = [0.1, 0.4, 1.0, 0.8, 0.3, 0.0]; // shape B
            let tpl: &[f32] = if kind == 0 { &a } else { &b };
            for (i, &v) in tpl.iter().enumerate() {
                let idx = peak + i;
                if idx < n {
                    data[idx] = v;
                }
            }
        }
        data
    }

    #[test]
    fn streaming_recovers_two_units() {
        let n = 2000usize;
        let window = SnippetWindow { pre: 2, post: 6 };
        let cfg = SorterConfig {
            match_threshold: 0.9,
            max_units: 8,
            learn_rate: 0.1,
            refractory_samples: 5,
            min_energy: 1e-3,
        };
        let mut sorter = Sorter::new(1, window, 0, n, cfg, 30_000.0);

        // Unit A at 100,300,500; Unit B at 200,400,600.
        let a_peaks = [100usize, 300, 500];
        let b_peaks = [200usize, 400, 600];
        let mut events = Vec::new();
        for &p in &a_peaks {
            events.push((p, 0u8));
        }
        for &p in &b_peaks {
            events.push((p, 1u8));
        }
        let data = make_chunk(n, &events);
        sorter.push_chunk(&data, n, 0);

        let mut spikes: Vec<SpikeEvent> = a_peaks.iter().map(|&p| ev(0, p as u64)).collect();
        spikes.extend(b_peaks.iter().map(|&p| ev(0, p as u64)));
        // Sort by time (as the detector would emit).
        spikes.sort_by_key(|e| e.sample_index);
        sorter.assign_spikes(&spikes);

        let sorting = sorter.finish();
        assert_eq!(sorting.n_units(), 2, "expected 2 units, got {}", sorting.n_units());
        assert_eq!(sorting.total_spikes(), 6);
    }

    #[test]
    fn batch_recovers_two_units_and_agrees_with_ground_truth() {
        let n = 2000usize;
        let window = SnippetWindow { pre: 2, post: 6 };
        let cfg = SorterConfig {
            match_threshold: 0.9,
            max_units: 8,
            learn_rate: 0.1,
            refractory_samples: 5,
            min_energy: 1e-3,
        };
        // Ground truth: A at even hundreds, B at odd hundreds.
        let a_peaks: Vec<usize> = (1..=8).map(|i| i * 200).collect();
        let b_peaks: Vec<usize> = (1..=8).map(|i| i * 200 + 100).collect();
        let mut events = Vec::new();
        for &p in &a_peaks {
            events.push((p, 0u8));
        }
        for &p in &b_peaks {
            events.push((p, 1u8));
        }
        let data = make_chunk(n, &events);
        let mut spikes: Vec<SpikeEvent> = a_peaks.iter().map(|&p| ev(0, p as u64)).collect();
        spikes.extend(b_peaks.iter().map(|&p| ev(0, p as u64)));
        spikes.sort_by_key(|e| e.sample_index);

        let chunks = vec![BatchChunk {
            data: &data,
            n_samples: n,
            base_index: 0,
            spikes: &spikes,
        }];
        let sorting = batch_sort(1, window, 0, n, cfg, 30_000.0, &chunks);
        assert_eq!(sorting.n_units(), 2);
        assert_eq!(sorting.total_spikes(), 16);

        // Agreement: each ground-truth set should map cleanly to ONE sorted unit.
        // Build the index->unit map from the sorting.
        let mut idx_to_unit = std::collections::BTreeMap::new();
        for u in &sorting.units {
            for &idx in &u.spike_indexes {
                idx_to_unit.insert(idx, u.id);
            }
        }
        let unit_of = |peaks: &[usize]| -> Option<u32> {
            let mut units: Vec<u32> = peaks
                .iter()
                .filter_map(|&p| idx_to_unit.get(&(p as u64)).copied())
                .collect();
            units.sort_unstable();
            units.dedup();
            if units.len() == 1 {
                Some(units[0])
            } else {
                None
            }
        };
        let ua = unit_of(&a_peaks).expect("unit A spikes split across units");
        let ub = unit_of(&b_peaks).expect("unit B spikes split across units");
        assert_ne!(ua, ub, "two ground-truth units collapsed into one");
    }
}
