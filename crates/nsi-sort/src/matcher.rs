//! Online template-matching unit assignment.
//!
//! Each *unit* owns a normalised waveform **template** (channel-major, the same
//! shape as a [`Snippet`](crate::snippet::Snippet)). For each incoming snippet
//! the matcher computes a normalised similarity against every template, assigns
//! to the best-matching unit when the similarity clears an acceptance
//! threshold, and otherwise spawns a new unit seeded from the snippet (subject
//! to a bounded maximum). Matched templates are updated as a running mean so
//! they sharpen over time. A per-unit refractory period suppresses assignments
//! that arrive too soon after a unit's previous spike.
//!
//! ## Similarity
//!
//! Similarity is the **cosine** of the angle between snippet and template,
//! `s·t / (‖s‖‖t‖)`, equal to the normalised cross-correlation at zero lag.
//! It is amplitude-invariant (a unit firing larger or smaller still matches its
//! own shape) and bounded in `[-1, 1]`, so a single threshold (e.g. `0.85`)
//! generalises across recordings.
//!
//! ## Allocation discipline
//!
//! The unit table is pre-sized to `max_units`; each unit's template buffer is
//! sized once. The per-snippet path (`assign`) reads the snippet and updates an
//! existing template in place — no allocation — unless a *new* unit is spawned,
//! which fills one already-reserved slot's buffer (still no growth of the
//! table itself).

use crate::snippet::Snippet;

/// Configuration for the online matcher / [`Sorter`](crate::sort::Sorter).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorterConfig {
    /// Cosine-similarity acceptance threshold in `[0, 1]`. A snippet is assigned
    /// to its best-matching unit only if the similarity is `>= match_threshold`;
    /// otherwise a new unit is spawned. Typical: `0.80`–`0.92`.
    pub match_threshold: f32,
    /// Maximum number of units. Once reached, snippets that match no existing
    /// unit are assigned to the closest unit regardless of threshold (bounded
    /// memory; never spawns beyond this).
    pub max_units: usize,
    /// Running-mean learning rate for template updates, in `(0, 1]`. The matched
    /// template moves `alpha` of the way toward each new (normalised) snippet:
    /// `template = (1-alpha)*template + alpha*snippet`. Smaller = more stable.
    pub learn_rate: f32,
    /// Per-unit refractory period in samples. A unit will not be assigned a
    /// second spike within this many samples of its previous one; the spike is
    /// re-routed to the next-best unit (or dropped if none qualifies).
    pub refractory_samples: u64,
    /// Minimum snippet energy (L2 norm) to be sortable. Snippets below this are
    /// treated as noise and rejected (no unit, no new unit).
    pub min_energy: f32,
}

impl Default for SorterConfig {
    fn default() -> Self {
        Self {
            match_threshold: 0.85,
            max_units: 16,
            learn_rate: 0.05,
            refractory_samples: 30,
            min_energy: 1e-6,
        }
    }
}

/// One learned unit: a normalised template plus running bookkeeping.
#[derive(Debug, Clone)]
struct UnitState {
    /// Channel-major template, **L2-normalised** to unit norm.
    template: Vec<f32>,
    /// Number of snippets assigned to this unit so far.
    count: u64,
    /// Absolute sample index of this unit's most recent assigned spike, plus the
    /// refractory window. Assignment is suppressed while `peak < refractory_end`.
    refractory_end: u64,
    /// Whether this slot holds a live unit.
    live: bool,
}

impl UnitState {
    fn empty(len: usize) -> Self {
        Self {
            template: vec![0.0; len],
            count: 0,
            refractory_end: 0,
            live: false,
        }
    }
}

/// The outcome of assigning one snippet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MatchOutcome {
    /// Assigned to an existing unit (its id) with the given cosine similarity.
    Matched {
        /// The assigned unit id (0-based, dense).
        unit: usize,
        /// Cosine similarity to the matched template.
        score: f32,
    },
    /// Spawned a new unit with the given id (seeded from this snippet).
    Spawned {
        /// The new unit id.
        unit: usize,
    },
    /// Rejected: the snippet was below the energy floor, or it landed inside a
    /// unit's refractory window with no acceptable alternative.
    Rejected,
}

/// A bounded, online template matcher.
#[derive(Debug, Clone)]
pub struct OnlineMatcher {
    cfg: SorterConfig,
    /// Fixed-capacity unit table (`max_units` slots, pre-allocated).
    units: Vec<UnitState>,
    /// Length of a template / snippet (`n_channels * window_len`).
    template_len: usize,
    /// Number of live units.
    n_units: usize,
}

impl OnlineMatcher {
    /// Builds a matcher for snippets of length `template_len`
    /// (`n_channels * window_len`).
    #[must_use]
    pub fn new(cfg: SorterConfig, template_len: usize) -> Self {
        let max_units = cfg.max_units.max(1);
        Self {
            cfg,
            units: (0..max_units).map(|_| UnitState::empty(template_len)).collect(),
            template_len,
            n_units: 0,
        }
    }

    /// Number of live units discovered so far.
    #[inline]
    #[must_use]
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// Number of spikes assigned to live `unit`, or `0` for an unknown id.
    #[inline]
    #[must_use]
    pub fn unit_count(&self, unit: usize) -> u64 {
        self.units.get(unit).filter(|u| u.live).map_or(0, |u| u.count)
    }

    /// The (normalised) template of live `unit`, or `None`.
    #[must_use]
    pub fn template(&self, unit: usize) -> Option<&[f32]> {
        self.units
            .get(unit)
            .filter(|u| u.live)
            .map(|u| u.template.as_slice())
    }

    /// Resets all units (keeps the allocated table).
    pub fn reset(&mut self) {
        for u in &mut self.units {
            u.live = false;
            u.count = 0;
            u.refractory_end = 0;
        }
        self.n_units = 0;
    }

    /// Assigns one snippet captured at absolute sample index `peak_index`,
    /// returning the [`MatchOutcome`].
    ///
    /// Does not allocate: it reads `snippet.data`, scores it against every live
    /// template, and updates the chosen template in place (or fills a reserved
    /// empty slot when spawning).
    pub fn assign(&mut self, snippet: &Snippet, peak_index: u64) -> MatchOutcome {
        debug_assert_eq!(snippet.data.len(), self.template_len);
        let energy = l2_norm(&snippet.data);
        if energy < self.cfg.min_energy {
            return MatchOutcome::Rejected;
        }

        // Score the snippet against every live template (cosine = dot of the
        // snippet's unit vector with the already-normalised template).
        let inv = 1.0 / energy;
        let mut best = -1.0f32;
        let mut best_unit = usize::MAX;
        let mut second_best = -1.0f32;
        let mut second_unit = usize::MAX;
        for (i, u) in self.units.iter().enumerate() {
            if !u.live {
                continue;
            }
            let score = dot(&snippet.data, &u.template) * inv;
            if score > best {
                second_best = best;
                second_unit = best_unit;
                best = score;
                best_unit = i;
            } else if score > second_best {
                second_best = score;
                second_unit = i;
            }
        }

        // No unit clears the threshold: spawn a new one if there is room. If the
        // table is full we fall through and force-assign to the closest unit
        // (bounded memory) — `best_unit` is the closest live unit.
        if best < self.cfg.match_threshold && self.n_units < self.units.len() {
            let unit = self.spawn(snippet, inv, peak_index);
            return MatchOutcome::Spawned { unit };
        }

        if best_unit == usize::MAX {
            // No live units and table somehow full (max_units == 0 guarded away).
            return MatchOutcome::Rejected;
        }

        // Refractory handling: if the best unit is still refractory, try the
        // runner-up; if that is also unavailable, reject.
        let chosen = if peak_index >= self.units[best_unit].refractory_end {
            Some((best_unit, best))
        } else if second_unit != usize::MAX
            && second_best >= self.cfg.match_threshold
            && peak_index >= self.units[second_unit].refractory_end
        {
            Some((second_unit, second_best))
        } else {
            None
        };

        match chosen {
            Some((unit, score)) => {
                self.update(unit, snippet, inv, peak_index);
                MatchOutcome::Matched { unit, score }
            }
            None => MatchOutcome::Rejected,
        }
    }

    /// Seeds a new unit in the first free slot from a snippet's unit vector.
    fn spawn(&mut self, snippet: &Snippet, inv: f32, peak_index: u64) -> usize {
        let slot = self
            .units
            .iter()
            .position(|u| !u.live)
            .expect("spawn called with a full table");
        let u = &mut self.units[slot];
        for (dst, &src) in u.template.iter_mut().zip(snippet.data.iter()) {
            *dst = src * inv;
        }
        u.live = true;
        u.count = 1;
        u.refractory_end = peak_index + self.cfg.refractory_samples;
        self.n_units += 1;
        slot
    }

    /// Updates a matched unit's template toward the snippet (running mean) and
    /// re-normalises, then advances its refractory window and count.
    fn update(&mut self, unit: usize, snippet: &Snippet, inv: f32, peak_index: u64) {
        let alpha = self.cfg.learn_rate.clamp(0.0, 1.0);
        let u = &mut self.units[unit];
        for (dst, &src) in u.template.iter_mut().zip(snippet.data.iter()) {
            let normed = src * inv;
            *dst = (1.0 - alpha) * *dst + alpha * normed;
        }
        renormalise(&mut u.template);
        u.count += 1;
        u.refractory_end = peak_index + self.cfg.refractory_samples;
    }
}

/// L2 norm of a vector.
#[inline]
fn l2_norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

/// Dot product of two equal-length slices.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Re-normalises `v` to unit L2 norm in place (no-op for a zero vector).
#[inline]
fn renormalise(v: &mut [f32]) {
    let n = l2_norm(v);
    if n > 0.0 {
        let inv = 1.0 / n;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snippet_from(data: Vec<f32>) -> Snippet {
        let len = data.len();
        Snippet {
            data,
            n_channels: 1,
            window_len: len,
        }
    }

    #[test]
    fn spawns_then_matches_same_shape() {
        let mut m = OnlineMatcher::new(SorterConfig::default(), 4);
        let a = snippet_from(vec![1.0, -2.0, 1.0, 0.0]);
        // First snippet spawns unit 0.
        assert_eq!(m.assign(&a, 0), MatchOutcome::Spawned { unit: 0 });
        // A scaled copy (same shape) far past refractory matches unit 0.
        let a2 = snippet_from(vec![3.0, -6.0, 3.0, 0.0]);
        match m.assign(&a2, 1000) {
            MatchOutcome::Matched { unit, score } => {
                assert_eq!(unit, 0);
                assert!(score > 0.99, "score = {score}");
            }
            other => panic!("expected match, got {other:?}"),
        }
        assert_eq!(m.n_units(), 1);
        assert_eq!(m.unit_count(0), 2);
    }

    #[test]
    fn distinct_shapes_spawn_distinct_units() {
        let mut m = OnlineMatcher::new(SorterConfig::default(), 4);
        let a = snippet_from(vec![1.0, -2.0, 1.0, 0.0]);
        let b = snippet_from(vec![0.0, 1.0, -2.0, 1.0]); // orthogonal-ish shape
        assert_eq!(m.assign(&a, 0), MatchOutcome::Spawned { unit: 0 });
        match m.assign(&b, 1000) {
            MatchOutcome::Spawned { unit } => assert_eq!(unit, 1),
            other => panic!("expected spawn, got {other:?}"),
        }
        assert_eq!(m.n_units(), 2);
    }

    #[test]
    fn refractory_reroutes_or_rejects() {
        let cfg = SorterConfig {
            refractory_samples: 100,
            ..SorterConfig::default()
        };
        let mut m = OnlineMatcher::new(cfg, 4);
        let a = snippet_from(vec![1.0, -2.0, 1.0, 0.0]);
        assert_eq!(m.assign(&a, 0), MatchOutcome::Spawned { unit: 0 });
        // A second spike of the SAME shape, 10 samples later (< refractory) with
        // no other unit available → rejected.
        let a2 = snippet_from(vec![1.0, -2.0, 1.0, 0.0]);
        assert_eq!(m.assign(&a2, 10), MatchOutcome::Rejected);
        // Past the refractory window it is accepted again.
        assert!(matches!(
            m.assign(&a2, 200),
            MatchOutcome::Matched { unit: 0, .. }
        ));
    }

    #[test]
    fn rejects_below_energy_floor() {
        let cfg = SorterConfig {
            min_energy: 1.0,
            ..SorterConfig::default()
        };
        let mut m = OnlineMatcher::new(cfg, 4);
        let tiny = snippet_from(vec![0.001, 0.0, 0.0, 0.0]);
        assert_eq!(m.assign(&tiny, 0), MatchOutcome::Rejected);
        assert_eq!(m.n_units(), 0);
    }

    #[test]
    fn bounded_units_never_exceed_max() {
        let cfg = SorterConfig {
            max_units: 2,
            match_threshold: 0.99, // force frequent spawns
            refractory_samples: 0,
            ..SorterConfig::default()
        };
        let mut m = OnlineMatcher::new(cfg, 3);
        // Many distinct shapes; only 2 units may ever exist.
        let shapes = [
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 1.0, 0.0],
        ];
        for (i, s) in shapes.iter().enumerate() {
            let _ = m.assign(&snippet_from(s.clone()), i as u64 * 10);
        }
        assert!(m.n_units() <= 2, "n_units = {}", m.n_units());
    }
}
