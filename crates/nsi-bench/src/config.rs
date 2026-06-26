//! Benchmark run configuration.
//!
//! A [`BenchConfig`] fully determines a run: stream geometry (channels, rate,
//! dtype, chunk size), the duration of the steady-state measurement window, and
//! the ring-buffer depth used by the runtime pipeline. The default models the
//! headline target: **1024 channels @ 20 kHz, i16, 256-sample chunks**.

use nsi_core::frame::Dtype;

/// The fully-specified parameters of one benchmark run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchConfig {
    /// Channel count to stream.
    pub n_channels: u32,
    /// Sample rate in milli-hertz (Hz × 1000). 20 kHz = `20_000_000`.
    pub sample_rate_milli_hz: u64,
    /// Sample dtype (the conformance baseline is `i16`).
    pub dtype: Dtype,
    /// Samples-per-channel per delivered frame (the chunk size).
    pub chunk_samples: u32,
    /// Duration of the steady-state measurement window, in milliseconds.
    pub measure_ms: u64,
    /// Warm-up duration before measurement starts, in milliseconds.
    pub warmup_ms: u64,
    /// Depth (in frames) of the SPSC ring between producer and consumer.
    pub ring_depth: usize,
    /// Fixed RNG seed for reproducible synthetic payloads.
    pub seed: u64,
}

impl BenchConfig {
    /// The headline configuration: 1024 channels @ 20 kHz, `i16`, 256-sample
    /// chunks, a 2 s warm-up and a 5 s measurement window.
    #[must_use]
    pub const fn headline_1024ch_20khz() -> Self {
        Self {
            n_channels: 1024,
            sample_rate_milli_hz: 20_000_000, // 20 kHz
            dtype: Dtype::I16,
            chunk_samples: 256,
            measure_ms: 5_000,
            warmup_ms: 2_000,
            ring_depth: 1024,
            seed: 0x5151_5151_2026_0625,
        }
    }

    /// Sample rate in whole hertz (truncating the milli-hertz fraction).
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u64 {
        self.sample_rate_milli_hz / 1000
    }

    /// Payload size of a single delivered frame, in bytes:
    /// `n_channels * chunk_samples * dtype.size()`.
    #[must_use]
    pub fn frame_payload_bytes(&self) -> usize {
        (self.n_channels as usize)
            .saturating_mul(self.chunk_samples as usize)
            .saturating_mul(self.dtype.size())
    }

    /// Expected delivered frame rate, in frames/s, for this geometry:
    /// `sample_rate_hz / chunk_samples`.
    #[must_use]
    pub fn expected_frames_per_sec(&self) -> f64 {
        if self.chunk_samples == 0 {
            return 0.0;
        }
        self.sample_rate_hz() as f64 / self.chunk_samples as f64
    }

    /// Nominal inter-frame interval, in nanoseconds, for this geometry.
    #[must_use]
    pub fn frame_interval_ns(&self) -> u64 {
        let fps = self.expected_frames_per_sec();
        if fps <= 0.0 {
            0
        } else {
            (1e9 / fps) as u64
        }
    }
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self::headline_1024ch_20khz()
    }
}
