//! Orchestration: wire emu -> runtime -> writer, run, and collect metrics.
//!
//! [`run`] builds the topology for a [`BenchConfig`], runs a warm-up window, then
//! a measured steady-state window, and returns a [`BenchOutcome`] (raw numbers)
//! that [`Report`] formats. The producer runs on the calling thread (via
//! [`EmuDevice::run_blocking`]); the consumer drains the SPSC ring on a spawned
//! thread, feeding the [`StubWriter`] and recording jitter histograms.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use nsi_core::device::{NeuralDevice, OverflowPolicy, StreamConfig};
use nsi_core::error::Result;
use nsi_core::version::Version;

use crate::alloc_track::Snapshot;
use crate::clock_src::MonoEpoch;
use crate::config::BenchConfig;
use crate::emu::EmuDevice;
use crate::runtime::{Consumer, Pipeline};
use crate::stats::{Histogram, Percentiles};
use crate::writer::StubWriter;

/// Raw results of a benchmark run, before formatting.
#[derive(Debug, Clone)]
pub struct BenchOutcome {
    /// The configuration that produced these results.
    pub config: BenchConfig,
    /// Frames produced by the device over the whole run (warm-up + measure).
    pub frames_produced: u64,
    /// Frames the writer committed over the whole run.
    pub frames_written: u64,
    /// Frames dropped by the pipeline due to ring overflow.
    pub frames_dropped: u64,
    /// Payload bytes the writer committed during the measurement window.
    pub measured_bytes: u64,
    /// Frames the writer committed during the measurement window.
    pub measured_frames: u64,
    /// Wall-clock nanoseconds of the measurement window.
    pub measured_ns: u64,
    /// Delivery jitter: producer-enqueue → consumer-dequeue latency.
    pub delivery: Percentiles,
    /// Writer service time: per-frame cost of [`StubWriter::write_frame`].
    pub service: Percentiles,
    /// Allocation delta observed on the consumer thread during measurement.
    pub consumer_alloc: Snapshot,
    /// Final writer checksum (telemetry; prevents dead-code elimination).
    pub checksum: u64,
}

impl BenchOutcome {
    /// Sustained delivered frame rate during the measurement window (frames/s).
    #[must_use]
    pub fn frames_per_sec(&self) -> f64 {
        if self.measured_ns == 0 {
            0.0
        } else {
            self.measured_frames as f64 * 1e9 / self.measured_ns as f64
        }
    }

    /// Sustained payload throughput during the measurement window (MB/s, 1e6).
    #[must_use]
    pub fn megabytes_per_sec(&self) -> f64 {
        if self.measured_ns == 0 {
            0.0
        } else {
            self.measured_bytes as f64 * 1e9 / self.measured_ns as f64 / 1e6
        }
    }

    /// Extrapolated payload throughput in GB/h (1e9 bytes, 3600 s).
    #[must_use]
    pub fn gigabytes_per_hour(&self) -> f64 {
        self.megabytes_per_sec() * 1e6 * 3600.0 / 1e9
    }
}

/// Builds a [`StreamConfig`] matching `cfg`.
fn stream_config(cfg: &BenchConfig) -> StreamConfig {
    StreamConfig {
        version: Version::CORE_V0,
        n_channels: cfg.n_channels,
        sample_rate_milli_hz: cfg.sample_rate_milli_hz,
        dtype: cfg.dtype,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: cfg.chunk_samples,
    }
}

/// Runs one benchmark and returns the raw outcome.
///
/// # Errors
///
/// Returns any error from the device negotiation path
/// ([`open`](NeuralDevice::open) / [`start`](NeuralDevice::start)).
pub fn run(cfg: &BenchConfig) -> Result<BenchOutcome> {
    let stream = stream_config(cfg);

    // --- Build the topology --------------------------------------------------
    let mut device = EmuDevice::new(cfg);
    device.open(&stream)?;
    let max_payload = device.payload_len();

    let (pipeline, consumer) = Pipeline::new(cfg.ring_depth, max_payload);
    let pipeline = Arc::new(pipeline);

    // Shared run epoch; producer and consumer both timestamp against it.
    let epoch = MonoEpoch::now();

    // Window boundaries (ns since epoch) the consumer uses to gate measurement.
    let warmup_until_ns = cfg.warmup_ms.saturating_mul(1_000_000);
    let measure_until_ns = warmup_until_ns + cfg.measure_ms.saturating_mul(1_000_000);

    // Producer stop coordination.
    let stop = Arc::new(AtomicBool::new(false));

    // --- Consumer thread -----------------------------------------------------
    let consumer_done = Arc::new(AtomicBool::new(false));
    let producer_done = Arc::new(AtomicBool::new(false));
    let total_written = Arc::new(AtomicU64::new(0));
    let checksum_out = Arc::new(AtomicU64::new(0));

    let consumer_handle = {
        let producer_done = Arc::clone(&producer_done);
        let total_written = Arc::clone(&total_written);
        let checksum_out = Arc::clone(&checksum_out);
        let consumer_done = Arc::clone(&consumer_done);
        thread::Builder::new()
            .name("nsi-bench-consumer".into())
            .spawn(move || -> ConsumerResult {
                consume_loop(
                    &consumer,
                    warmup_until_ns,
                    measure_until_ns,
                    &producer_done,
                    &total_written,
                    &checksum_out,
                    &consumer_done,
                )
            })
            .expect("spawn consumer thread")
    };

    // --- Producer (this thread) ---------------------------------------------
    device.start(pipeline.as_ref())?;

    // Run the production loop until the measurement window closes. We bound the
    // producer by time via the stop flag, flipped by a tiny watchdog thread so
    // the busy-spin producer terminates deterministically.
    let watchdog = {
        let stop = Arc::clone(&stop);
        let epoch_origin = epoch;
        thread::Builder::new()
            .name("nsi-bench-watchdog".into())
            .spawn(move || {
                // Spin (not sleep) until the window elapses, then signal stop.
                while epoch_origin.elapsed_ns() < measure_until_ns + 50_000_000 {
                    std::hint::spin_loop();
                }
                stop.store(true, Ordering::Relaxed);
            })
            .expect("spawn watchdog thread")
    };

    // Drive frames; `run_blocking` observes the device run flag, which `stop`
    // flips below once the watchdog fires.
    let frames_produced = {
        // Bridge the external `stop` flag into the device's run flag by polling
        // inside a thin wrapper: we simply stop the device when the watchdog
        // signals, from this thread, between batches.
        run_producer(&mut device, pipeline.as_ref(), &epoch, &stop)
    };

    // Producer is done; let the consumer drain the tail and exit.
    producer_done.store(true, Ordering::Release);
    let _ = watchdog.join();
    let _ = device.stop();

    let ConsumerResult {
        delivery,
        service,
        measured_bytes,
        measured_frames,
        measure_window_ns,
        alloc_delta,
    } = consumer_handle.join().expect("join consumer thread");

    let frames_written = total_written.load(Ordering::Relaxed);
    let checksum = checksum_out.load(Ordering::Relaxed);

    Ok(BenchOutcome {
        config: *cfg,
        frames_produced,
        frames_written,
        frames_dropped: pipeline.dropped(),
        measured_bytes,
        measured_frames,
        measured_ns: measure_window_ns,
        delivery: delivery.percentiles(),
        service: service.percentiles(),
        consumer_alloc: alloc_delta,
        checksum,
    })
}

/// Drives the device producer until `stop` is set, returning frames produced.
fn run_producer(
    device: &mut EmuDevice,
    sink: &dyn nsi_core::device::FrameSink,
    epoch: &MonoEpoch,
    stop: &Arc<AtomicBool>,
) -> u64 {
    // `run_blocking` owns the windowed production loop: it paces to the
    // configured rate and exits when *either* the device run flag clears (via
    // `device.stop()`) or the shared `stop` flag is set by the watchdog. We
    // therefore drive it in a single call, handing it the `stop` flag and no
    // frame cap — the watchdog bounds the run by wall-clock time.
    device.run_blocking(sink, epoch, stop, None)
}

/// What the consumer thread returns.
struct ConsumerResult {
    delivery: Histogram,
    service: Histogram,
    measured_bytes: u64,
    measured_frames: u64,
    measure_window_ns: u64,
    alloc_delta: Snapshot,
}

/// The consumer drain loop: drains the ring, feeds the writer, records jitter,
/// and gates byte/frame accounting to the measurement window.
#[allow(clippy::too_many_arguments)]
fn consume_loop(
    consumer: &Consumer,
    warmup_until_ns: u64,
    measure_until_ns: u64,
    producer_done: &AtomicBool,
    total_written: &AtomicU64,
    checksum_out: &AtomicU64,
    consumer_done: &AtomicBool,
) -> ConsumerResult {
    let mut writer = StubWriter::new();
    let mut delivery = Histogram::new_latency_ns();
    let mut service = Histogram::new_latency_ns();

    let mut measured_bytes = 0u64;
    let mut measured_frames = 0u64;
    let mut measure_started_ns = 0u64;
    let mut measure_ended_ns = 0u64;

    // Allocation snapshot around the measurement window only.
    let mut alloc_start = Snapshot::default();
    let mut alloc_captured = false;
    let mut alloc_delta = Snapshot::default();

    loop {
        let drained = consumer.try_drain_one(|d| {
            let dequeue_ns = consumer.now_ns();
            // Delivery jitter: enqueue → dequeue.
            let delivered = dequeue_ns.saturating_sub(d.enqueued_ns);

            // Writer service time around the (representative) write.
            let t0 = consumer.now_ns();
            writer.write_frame(&d.frame);
            let t1 = consumer.now_ns();
            let svc = t1.saturating_sub(t0);

            let in_window = dequeue_ns >= warmup_until_ns && dequeue_ns < measure_until_ns;
            (delivered, svc, dequeue_ns, d.frame.payload().len(), in_window)
        });

        match drained {
            Some((delivered, svc, dequeue_ns, bytes, in_window)) => {
                if in_window {
                    if !alloc_captured {
                        alloc_start = Snapshot::capture();
                        alloc_captured = true;
                        measure_started_ns = dequeue_ns;
                    }
                    delivery.record(delivered);
                    service.record(svc);
                    measured_bytes += bytes as u64;
                    measured_frames += 1;
                    measure_ended_ns = dequeue_ns;
                }
                total_written.fetch_add(1, Ordering::Relaxed);
            }
            None => {
                // Ring empty. If the producer is finished, we are done.
                if producer_done.load(Ordering::Acquire) {
                    break;
                }
                std::hint::spin_loop();
            }
        }
    }

    if alloc_captured {
        alloc_delta = Snapshot::capture().delta(&alloc_start);
    }

    checksum_out.store(writer.checksum(), Ordering::Relaxed);
    consumer_done.store(true, Ordering::Release);

    let measure_window_ns = measure_ended_ns.saturating_sub(measure_started_ns);
    ConsumerResult {
        delivery,
        service,
        measured_bytes,
        measured_frames,
        measure_window_ns,
        alloc_delta,
    }
}
