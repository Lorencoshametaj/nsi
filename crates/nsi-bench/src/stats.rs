//! Latency statistics: a fixed-bucket histogram and tail percentiles.
//!
//! The histogram is allocated once (at construction) and never reallocates, so
//! recording a sample on the hot path is allocation-free. Buckets are
//! coarse-log spaced over nanosecond latencies: a small set of linear buckets
//! at the low end (sub-microsecond resolution) then power-of-two buckets out to
//! ~17 s, which comfortably covers per-frame intervals at any realistic rate.

/// A pre-allocated latency histogram over nanosecond samples.
///
/// Recording is `O(1)` and allocation-free. The histogram retains the exact
/// `min`, `max`, `count`, and `sum` alongside the bucket counts so the mean and
/// extremes are exact even though percentiles are bucket-quantized.
#[derive(Debug, Clone)]
pub struct Histogram {
    /// Per-bucket counts; `buckets[i]` counts samples in `[edge(i), edge(i+1))`.
    buckets: Vec<u64>,
    /// Inclusive lower edge (ns) of each bucket; `edges.len() == buckets.len()`.
    edges: Vec<u64>,
    count: u64,
    sum_ns: u128,
    min_ns: u64,
    max_ns: u64,
}

impl Histogram {
    /// Builds the default nanosecond latency histogram.
    ///
    /// Edges: `0,16,32,..` linear to 1 µs, then doubling buckets out past 17 s.
    #[must_use]
    pub fn new_latency_ns() -> Self {
        let mut edges: Vec<u64> = Vec::new();
        // Linear region: 0..1024 ns in 16 ns steps (fine sub-µs resolution).
        let mut e = 0u64;
        while e < 1024 {
            edges.push(e);
            e += 16;
        }
        // Geometric region: 1 µs (1024 ns) doubling to ~2^34 ns ≈ 17.2 s.
        let mut g = 1024u64;
        while g <= (1u64 << 34) {
            edges.push(g);
            g <<= 1;
        }
        let n = edges.len();
        Self {
            buckets: vec![0; n],
            edges,
            count: 0,
            sum_ns: 0,
            min_ns: u64::MAX,
            max_ns: 0,
        }
    }

    /// Records one nanosecond sample. Allocation-free, `O(log n)` bucket search.
    #[inline]
    pub fn record(&mut self, ns: u64) {
        // Largest edge `<= ns` (the histogram's lowest edge is 0, so this always
        // finds a bucket).
        let idx = match self.edges.binary_search(&ns) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        self.buckets[idx] += 1;
        self.count += 1;
        self.sum_ns += u128::from(ns);
        self.min_ns = self.min_ns.min(ns);
        self.max_ns = self.max_ns.max(ns);
    }

    /// Total number of recorded samples.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Minimum observed sample (ns), or `0` if empty.
    #[must_use]
    pub fn min_ns(&self) -> u64 {
        if self.count == 0 {
            0
        } else {
            self.min_ns
        }
    }

    /// Maximum observed sample (ns).
    #[must_use]
    pub fn max_ns(&self) -> u64 {
        self.max_ns
    }

    /// Exact arithmetic mean (ns), or `0` if empty.
    #[must_use]
    pub fn mean_ns(&self) -> u64 {
        if self.count == 0 {
            0
        } else {
            u64::try_from(self.sum_ns / u128::from(self.count)).unwrap_or(u64::MAX)
        }
    }

    /// Bucket-quantized quantile in `[0,1]` (returns the bucket lower edge that
    /// the cumulative count crosses). Returns `0` if empty.
    #[must_use]
    pub fn quantile_ns(&self, q: f64) -> u64 {
        if self.count == 0 {
            return 0;
        }
        let q = q.clamp(0.0, 1.0);
        // Target rank (1-based) within the cumulative distribution.
        let target = (q * self.count as f64).ceil() as u64;
        let target = target.max(1);
        let mut cum = 0u64;
        for (i, &c) in self.buckets.iter().enumerate() {
            cum += c;
            if cum >= target {
                return self.edges[i];
            }
        }
        self.max_ns
    }

    /// Collects the standard tail percentile set.
    #[must_use]
    pub fn percentiles(&self) -> Percentiles {
        Percentiles {
            count: self.count,
            min_ns: self.min_ns(),
            mean_ns: self.mean_ns(),
            p50_ns: self.quantile_ns(0.50),
            p99_ns: self.quantile_ns(0.99),
            p999_ns: self.quantile_ns(0.999),
            max_ns: self.max_ns(),
        }
    }
}

impl Default for Histogram {
    fn default() -> Self {
        Self::new_latency_ns()
    }
}

/// A summarized percentile set over a [`Histogram`], in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Percentiles {
    /// Number of samples summarized.
    pub count: u64,
    /// Minimum observed sample.
    pub min_ns: u64,
    /// Exact arithmetic mean.
    pub mean_ns: u64,
    /// Median (50th percentile, bucket-quantized).
    pub p50_ns: u64,
    /// 99th percentile (bucket-quantized).
    pub p99_ns: u64,
    /// 99.9th percentile (bucket-quantized).
    pub p999_ns: u64,
    /// Maximum observed sample.
    pub max_ns: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_histogram_is_zeroed() {
        let h = Histogram::new_latency_ns();
        assert_eq!(h.count(), 0);
        assert_eq!(h.mean_ns(), 0);
        assert_eq!(h.quantile_ns(0.5), 0);
    }

    #[test]
    fn uniform_samples_have_sane_percentiles() {
        let mut h = Histogram::new_latency_ns();
        for ns in 0..10_000u64 {
            h.record(ns);
        }
        assert_eq!(h.count(), 10_000);
        assert_eq!(h.min_ns(), 0);
        assert_eq!(h.max_ns(), 9_999);
        let p = h.percentiles();
        // Median should land in the lower half, p99.9 in the far tail.
        assert!(p.p50_ns <= p.p99_ns);
        assert!(p.p99_ns <= p.p999_ns);
        assert!(p.p999_ns <= p.max_ns);
        // Mean of 0..9999 is 4999 (exact, not bucketed).
        assert_eq!(p.mean_ns, 4_999);
    }

    #[test]
    fn record_is_monotone_in_count() {
        let mut h = Histogram::new_latency_ns();
        h.record(500);
        h.record(50_000);
        h.record(5_000_000);
        assert_eq!(h.count(), 3);
    }
}
