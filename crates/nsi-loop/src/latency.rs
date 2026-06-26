//! Round-trip latency instrumentation (min / mean / p99).

/// A summary of recorded latencies, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatencyStats {
    /// Number of samples recorded.
    pub count: u64,
    /// Minimum latency (ns); `0` if no samples.
    pub min_ns: u64,
    /// Maximum latency (ns); `0` if no samples.
    pub max_ns: u64,
    /// Arithmetic mean latency (ns); `0` if no samples.
    pub mean_ns: u64,
    /// 99th-percentile latency (ns); `0` if no samples.
    pub p99_ns: u64,
}

impl LatencyStats {
    /// The all-zero stats for an empty tracker.
    pub const EMPTY: LatencyStats = LatencyStats {
        count: 0,
        min_ns: 0,
        max_ns: 0,
        mean_ns: 0,
        p99_ns: 0,
    };
}

/// A fixed-capacity latency tracker.
///
/// Keeps a running min/max/sum/count for exact mean/min/max plus a bounded
/// reservoir of recent samples for an approximate p99 (sorted on demand in
/// [`stats`](LatencyTracker::stats)). Recording after the reservoir fills
/// overwrites the oldest slot, so steady-state recording never allocates.
#[derive(Debug, Clone)]
pub struct LatencyTracker {
    samples: Vec<u64>,
    capacity: usize,
    next: usize,
    count: u64,
    sum: u128,
    min_ns: u64,
    max_ns: u64,
}

impl LatencyTracker {
    /// Builds a tracker holding up to `capacity` recent samples for the
    /// percentile estimate. `capacity` is clamped to at least 1.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            samples: Vec::with_capacity(capacity),
            capacity,
            next: 0,
            count: 0,
            sum: 0,
            min_ns: 0,
            max_ns: 0,
        }
    }

    /// Records one latency sample (nanoseconds).
    pub fn record(&mut self, ns: u64) {
        if self.count == 0 {
            self.min_ns = ns;
            self.max_ns = ns;
        } else {
            self.min_ns = self.min_ns.min(ns);
            self.max_ns = self.max_ns.max(ns);
        }
        self.count += 1;
        self.sum += ns as u128;
        if self.samples.len() < self.capacity {
            self.samples.push(ns);
        } else {
            self.samples[self.next] = ns;
            self.next = (self.next + 1) % self.capacity;
        }
    }

    /// Number of samples recorded.
    #[inline]
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Computes the current statistics. Sorts a copy of the reservoir for the
    /// percentile, so this is O(n log n) in the reservoir size.
    #[must_use]
    pub fn stats(&self) -> LatencyStats {
        if self.count == 0 {
            return LatencyStats::EMPTY;
        }
        let mean_ns = (self.sum / self.count as u128) as u64;
        let mut sorted = self.samples.clone();
        sorted.sort_unstable();
        // Nearest-rank p99 over the reservoir.
        let idx = (((sorted.len() as f64) * 0.99).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        let p99_ns = sorted[idx];
        LatencyStats {
            count: self.count,
            min_ns: self.min_ns,
            max_ns: self.max_ns,
            mean_ns,
            p99_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_is_zero() {
        let t = LatencyTracker::with_capacity(16);
        assert_eq!(t.stats(), LatencyStats::EMPTY);
    }

    #[test]
    fn min_mean_max_p99() {
        let mut t = LatencyTracker::with_capacity(1000);
        for i in 1..=100u64 {
            t.record(i * 1000);
        }
        let s = t.stats();
        assert_eq!(s.count, 100);
        assert_eq!(s.min_ns, 1000);
        assert_eq!(s.max_ns, 100_000);
        assert_eq!(s.mean_ns, 50_500);
        // p99 (nearest-rank over 100 samples) = 99th value = 99_000.
        assert_eq!(s.p99_ns, 99_000);
    }

    #[test]
    fn reservoir_wraps_without_growth() {
        let mut t = LatencyTracker::with_capacity(4);
        for i in 0..100u64 {
            t.record(i);
        }
        assert_eq!(t.count(), 100);
        assert_eq!(t.samples.len(), 4);
        assert_eq!(t.stats().max_ns, 99); // exact max is retained outside reservoir
    }
}
