//! Human-readable formatting of a [`BenchOutcome`].
//!
//! [`Report`] borrows a finished [`BenchOutcome`] and renders it as a compact,
//! aligned text block via [`core::fmt::Display`]: the run configuration, the
//! sustained throughput (frames/s, MB/s, extrapolated GB/h), the per-frame
//! delivery and writer-service jitter percentiles, and the hot-path allocation
//! delta observed on the consumer thread.
//!
//! It performs no measurement of its own — it is a pure view over the raw
//! numbers the [`harness`](crate::harness) collected, so the same outcome can be
//! formatted, asserted on, or serialized independently.

use core::fmt;

use crate::harness::BenchOutcome;
use crate::stats::Percentiles;

/// A formatted view over a [`BenchOutcome`].
///
/// Construct with [`Report::new`] (or `BenchOutcome::into`/`From`) and print it;
/// the [`Display`](fmt::Display) impl renders the full summary.
#[derive(Debug, Clone)]
pub struct Report<'a> {
    outcome: &'a BenchOutcome,
}

impl<'a> Report<'a> {
    /// Wraps a finished [`BenchOutcome`] for display.
    #[must_use]
    pub fn new(outcome: &'a BenchOutcome) -> Self {
        Self { outcome }
    }

    /// The underlying outcome.
    #[must_use]
    pub fn outcome(&self) -> &BenchOutcome {
        self.outcome
    }

    /// `true` if the consumer thread performed **no heap allocation** (no
    /// `alloc`, no `realloc`) during the measurement window — the hot-path
    /// zero-allocation property the NSI contract demands.
    ///
    /// Note this deliberately ignores `free` calls: a deallocation of a buffer
    /// allocated *before* the window does not allocate on the hot path. (The
    /// stricter [`is_quiescent`](crate::alloc_track::Snapshot::is_quiescent),
    /// which also forbids frees, is reported verbatim in the summary line.)
    /// Only meaningful when the counting global allocator is installed (see
    /// [`alloc_track`](crate::alloc_track)); otherwise the counters stay at zero
    /// and this trivially returns `true`.
    #[must_use]
    pub fn hot_path_zero_alloc(&self) -> bool {
        let a = &self.outcome.consumer_alloc;
        a.alloc_calls == 0 && a.realloc_calls == 0
    }
}

impl<'a> From<&'a BenchOutcome> for Report<'a> {
    fn from(outcome: &'a BenchOutcome) -> Self {
        Self::new(outcome)
    }
}

/// Formats a nanosecond duration with an adaptive unit (ns / µs / ms / s).
fn fmt_ns(ns: u64) -> String {
    if ns < 1_000 {
        format!("{ns} ns")
    } else if ns < 1_000_000 {
        format!("{:.2} µs", ns as f64 / 1e3)
    } else if ns < 1_000_000_000 {
        format!("{:.2} ms", ns as f64 / 1e6)
    } else {
        format!("{:.3} s", ns as f64 / 1e9)
    }
}

/// Renders one percentile set as an aligned, named row block.
fn write_percentiles(f: &mut fmt::Formatter<'_>, label: &str, p: &Percentiles) -> fmt::Result {
    writeln!(f, "  {label} (n={}):", p.count)?;
    writeln!(
        f,
        "    min {:>10}  mean {:>10}  p50 {:>10}",
        fmt_ns(p.min_ns),
        fmt_ns(p.mean_ns),
        fmt_ns(p.p50_ns),
    )?;
    writeln!(
        f,
        "    p99 {:>10}  p99.9 {:>10}  max {:>10}",
        fmt_ns(p.p99_ns),
        fmt_ns(p.p999_ns),
        fmt_ns(p.max_ns),
    )
}

impl fmt::Display for Report<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let o = self.outcome;
        let cfg = &o.config;

        writeln!(f, "NSI benchmark report")?;
        writeln!(f, "====================")?;

        // --- Configuration ---------------------------------------------------
        writeln!(f, "config:")?;
        writeln!(
            f,
            "  {} channels @ {} Hz, {:?}, {}-sample chunks",
            cfg.n_channels,
            cfg.sample_rate_hz(),
            cfg.dtype,
            cfg.chunk_samples,
        )?;
        writeln!(
            f,
            "  frame payload {} bytes, expected {:.1} frames/s ({} ring depth)",
            cfg.frame_payload_bytes(),
            cfg.expected_frames_per_sec(),
            cfg.ring_depth,
        )?;
        writeln!(
            f,
            "  warm-up {} ms, measure {} ms",
            cfg.warmup_ms, cfg.measure_ms,
        )?;

        // --- Throughput ------------------------------------------------------
        writeln!(f, "throughput (measured window: {}):", fmt_ns(o.measured_ns))?;
        writeln!(
            f,
            "  {:.1} frames/s, {:.1} MB/s, {:.2} GB/h",
            o.frames_per_sec(),
            o.megabytes_per_sec(),
            o.gigabytes_per_hour(),
        )?;
        writeln!(
            f,
            "  measured: {} frames, {} bytes",
            o.measured_frames, o.measured_bytes,
        )?;

        // --- Frame accounting ------------------------------------------------
        writeln!(f, "frames:")?;
        writeln!(
            f,
            "  produced {}, written {}, dropped {}",
            o.frames_produced, o.frames_written, o.frames_dropped,
        )?;

        // --- Jitter ----------------------------------------------------------
        writeln!(f, "jitter:")?;
        write_percentiles(f, "delivery (enqueue -> dequeue)", &o.delivery)?;
        write_percentiles(f, "writer service time", &o.service)?;

        // --- Allocation ------------------------------------------------------
        let a = &o.consumer_alloc;
        writeln!(f, "hot-path allocations (consumer thread, measured window):")?;
        writeln!(
            f,
            "  {} alloc, {} realloc, {} free, {} bytes  [{}]",
            a.alloc_calls,
            a.realloc_calls,
            a.free_calls,
            a.alloc_bytes,
            if self.hot_path_zero_alloc() {
                if a.is_quiescent() {
                    "ZERO-ALLOC (fully quiescent)"
                } else {
                    "ZERO-ALLOC (no alloc/realloc; frees of pre-window buffers)"
                }
            } else {
                "ALLOCATED — hot-path contract violated"
            },
        )?;

        // --- Telemetry -------------------------------------------------------
        write!(f, "checksum: 0x{:016x}", o.checksum)
    }
}
