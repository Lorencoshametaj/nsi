//! `nsid demo` — a self-contained, zero-external-data end-to-end proof.
//!
//! The demo runs the whole NSI stack with no input files and no network:
//!
//! 1. **Synthesize** a short multi-channel recording with `nsi-driver-emu`,
//!    writing it to BOTH an Open Ephys binary store AND a Zarr v2 store via
//!    `nsi-store`.
//! 2. **Replay** the Zarr store with `nsi-driver-file` through the `nsi-dsp`
//!    pipeline (band-pass + CAR + detect) into a NEW Zarr store, driving a
//!    `nsi-loop` closed-loop stimulator on the detected spikes.
//! 3. **Re-read** the output store and print a report: frames in/out, bytes,
//!    spikes detected, closed-loop latency percentiles, hot-path allocations,
//!    and a PASS/FAIL on the read-back round trip.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use nsi_core::device::{FrameSink, NeuralDevice, OverflowPolicy, StreamConfig};
use nsi_core::frame::{AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameKind};
use nsi_core::version::Version;
use nsi_driver_emu::{SyntheticConfig, SyntheticDevice, Waveform, WaveformParams};
use nsi_driver_file::RecordingSource;
use nsi_dsp::{Pipeline, PipelineConfig, SpikeEvent};
use nsi_loop::{ClosedLoop, ClosedLoopConfig, StimTargeting, StimTemplate, TriggerPolicy};
use nsi_sort::{Sorter, SnippetWindow, SorterConfig};
use nsi_store::{
    OpenEphysReader, OpenEphysWriter, RecordingMeta, WriterSink, ZarrReader, ZarrWriter,
};

use crate::args::DemoArgs;

const CHUNK: u32 = 1024;

/// Runs the `demo` command.
pub fn run(args: &DemoArgs, out: &mut dyn Write) -> Result<(), String> {
    let n_channels = args.channels.max(1);
    let rate_hz = args.rate_hz.max(1.0);
    let frames = args.frames.max(1);

    // A unique working directory under the chosen root (or the temp dir).
    let base = demo_dir(args)?;
    std::fs::create_dir_all(&base).map_err(|_| "cannot create demo dir")?;
    let zarr_in = base.join("synth.zarr");
    let oe_in = base.join("synth_oe");
    let zarr_out = base.join("processed.zarr");

    let _ = writeln!(out, "== nsid demo ==");
    let _ = writeln!(out, "workdir: {}", base.display());
    let _ = writeln!(
        out,
        "config: {} ch @ {:.0} Hz, {} frames x {} samp",
        n_channels, rate_hz, frames, CHUNK
    );

    // ---- Stage 1: synthesize -> Zarr + Open Ephys -------------------------
    let synth_samples = synthesize(n_channels, rate_hz, frames, &zarr_in, &oe_in, out)?;

    // ---- Stage 2: replay Zarr -> DSP -> closed loop + SORT -> new Zarr ----
    let result = process_closed_loop(&zarr_in, &zarr_out, &base, rate_hz, out)?;

    // ---- Stage 3: read back + verify --------------------------------------
    let _ = writeln!(out, "-- read-back + verify --");
    let zr = ZarrReader::open(&zarr_out).map_err(|e| e.to_string())?;
    let read_samples = zr.n_samples();
    let read_channels = zr.n_channels();
    let read_rate = zr.sample_rate_hz();
    // Pull the full output back and account its bytes.
    let interleaved = zr
        .read_interleaved(0, read_samples as usize)
        .map_err(|e| e.to_string())?;
    let out_bytes = interleaved.len() * 2;

    // Cross-check the Open Ephys store written in stage 1 reads identically to
    // the Zarr store of the same synthetic source (format-independence proof).
    let oer = OpenEphysReader::open(&oe_in).map_err(|e| e.to_string())?;
    let zr_in = ZarrReader::open(&zarr_in).map_err(|e| e.to_string())?;
    let oe_first = oer.read_interleaved(0, 64).map_err(|e| e.to_string())?;
    let zr_first = zr_in.read_interleaved(0, 64).map_err(|e| e.to_string())?;
    let formats_agree = oe_first == zr_first
        && oer.n_samples() == zr_in.n_samples()
        && oer.n_channels() == zr_in.n_channels();

    // Round-trip checks: geometry preserved, samples present, formats agree,
    // and the full chain produced a non-empty sorting.
    let geometry_ok = read_channels == n_channels && (read_rate - rate_hz).abs() < 1.0;
    let samples_ok = read_samples == synth_samples && read_samples > 0;
    let spikes_ok = result.spikes > 0;
    let sort_ok = result.units_found > 0 && result.sorted_spikes > 0;
    let pass = geometry_ok && samples_ok && spikes_ok && formats_agree && sort_ok;

    let _ = writeln!(
        out,
        "synth samples/ch: {}  output samples/ch: {}  output bytes: {}",
        synth_samples, read_samples, out_bytes
    );
    let _ = writeln!(
        out,
        "output store: {} ch @ {:.0} Hz (Zarr v2, <i2)",
        read_channels, read_rate
    );
    let _ = writeln!(
        out,
        "format cross-check (OpenEphys == Zarr for synth source): {}",
        if formats_agree { "MATCH" } else { "MISMATCH" }
    );

    // ---- Report -----------------------------------------------------------
    let _ = writeln!(out, "-- report --");
    let _ = writeln!(
        out,
        "frames in:  {}   frames out: {}",
        result.frames_in, result.frames_out
    );
    let _ = writeln!(out, "spikes detected: {}", result.spikes);
    let _ = writeln!(
        out,
        "spike sort: {} units, {} spikes sorted -> {}",
        result.units_found,
        result.sorted_spikes,
        result.sorting_npz.display()
    );
    let _ = writeln!(
        out,
        "closed-loop stims: {} issued, {} accepted",
        result.loop_fired, result.loop_accepted
    );
    let s = result.latency;
    let _ = writeln!(
        out,
        "closed-loop latency (ns): min={} mean={} p99={} max={} n={}",
        s.min_ns, s.mean_ns, s.p99_ns, s.max_ns, s.count
    );
    let _ = writeln!(
        out,
        "hot-path allocations (steady-state per-frame): {}",
        result.hotpath_allocs
    );
    let _ = writeln!(
        out,
        "geometry round-trip: {}   samples round-trip: {}   spikes>0: {}   sort>0: {}",
        yn(geometry_ok),
        yn(samples_ok),
        yn(spikes_ok),
        yn(sort_ok)
    );
    let _ = writeln!(out, "RESULT: {}", if pass { "PASS" } else { "FAIL" });

    if pass {
        Ok(())
    } else {
        Err("demo verification FAILED".to_string())
    }
}

/// What the closed-loop processing stage produced.
struct ProcessResult {
    frames_in: u64,
    frames_out: u64,
    spikes: u64,
    loop_fired: u64,
    loop_accepted: u64,
    latency: nsi_loop::LatencyStats,
    hotpath_allocs: u64,
    /// Units recovered by the spike sorter over the replayed recording.
    units_found: usize,
    /// Total spikes assigned to units by the sorter.
    sorted_spikes: u64,
    /// Path of the SpikeInterface-readable `.npz` sorting written by the demo.
    sorting_npz: PathBuf,
}

/// Stage 1: synthesize `frames` chunks and write them to both stores. Returns
/// the total samples-per-channel written.
// The emulator config seeds many independent fields (and nested waveform
// fields) post-`default`; struct-update would not read more clearly here.
#[allow(clippy::field_reassign_with_default)]
fn synthesize(
    n_channels: u32,
    rate_hz: f64,
    frames: u64,
    zarr_in: &Path,
    oe_in: &Path,
    out: &mut dyn Write,
) -> Result<u64, String> {
    let _ = writeln!(out, "-- stage 1: synthesize -> Zarr + Open Ephys --");
    let rate_milli = (rate_hz * 1000.0).round() as u64;

    // Use the emulator's realistic `Extracellular` waveform: a low-amplitude
    // noisy baseline plus a SPARSE, refractory-respecting biphasic spike train
    // (~8 Hz/channel by default, the shape a threshold detector / template
    // sorter is meant to work on). This is exactly what `--source emu` streams
    // live, so the demo's detected rate matches the live emulator's true rate
    // (rather than the old hard-coded ~50 Hz transient injection).
    let mut cfg = SyntheticConfig::default();
    cfg.max_channels = n_channels;
    cfg.sample_rates_milli_hz = vec![rate_milli];
    cfg.dtypes = vec![Dtype::I16];
    cfg.stim_capable = false;
    cfg.waveform.waveform = Waveform::Extracellular;
    let wave: WaveformParams = cfg.waveform;
    let dev = SyntheticDevice::new(cfg);

    let meta = RecordingMeta::from_descriptor(dev.descriptor(), n_channels, rate_hz);
    let zw = ZarrWriter::create(zarr_in, meta.clone(), CHUNK as usize).map_err(|e| e.to_string())?;
    let ow = OpenEphysWriter::create(oe_in, meta).map_err(|e| e.to_string())?;
    let dual = DualSink {
        a: &zw as &dyn nsi_core::device::FrameSink,
        b: &ow as &dyn nsi_core::device::FrameSink,
    };

    // Per-channel templates are assigned deterministically from (seed, channel),
    // so the spike trains are already distinct and asynchronous across channels
    // — exactly what the common-median reference needs to leave them intact.
    let sample_scale = i16::MAX as f64;

    let mut payload: Vec<u8> = Vec::with_capacity(CHUNK as usize * n_channels as usize * 2);
    let mut sample_cursor: u64 = 0;
    for _ in 0..frames {
        payload.clear();
        for s in 0..CHUNK as usize {
            let abs = sample_cursor + s as u64;
            for c in 0..n_channels {
                let v = wave.sample(c, abs, rate_hz) * sample_scale;
                let q = v.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16;
                payload.extend_from_slice(&q.to_le_bytes());
            }
        }
        let mut h = make_i16_header(n_channels as u16, CHUNK, dev.descriptor().device_id);
        h.device_clock_ts = sample_cursor;
        let frame = AcquisitionFrame::new(&h, &payload).map_err(|e| e.to_string())?;
        dual.on_frame(&frame);
        sample_cursor += CHUNK as u64;
    }
    zw.finish().map_err(|e| e.to_string())?;
    ow.finish().map_err(|e| e.to_string())?;

    let samples = zw.samples_written();
    let _ = writeln!(
        out,
        "wrote {} samples/ch to {} and {}",
        samples,
        zarr_in.display(),
        oe_in.display()
    );
    Ok(samples)
}

/// Stage 2: replay the Zarr input through the DSP pipeline + closed loop,
/// persisting the filtered traces to a new Zarr store.
#[allow(clippy::field_reassign_with_default)]
fn process_closed_loop(
    zarr_in: &Path,
    zarr_out: &Path,
    base: &Path,
    rate_hz: f64,
    out: &mut dyn Write,
) -> Result<ProcessResult, String> {
    let _ = writeln!(
        out,
        "-- stage 2: replay -> bandpass+CAR+detect -> closed loop + sort --"
    );
    let src = RecordingSource::open(zarr_in, None).map_err(|e| e.to_string())?;
    let n_channels = src.n_channels();
    let total = src.n_samples();
    let real_rate = src.sample_rate_hz();

    // Output store for the processed traces.
    let meta = RecordingMeta::new(n_channels, real_rate);
    let writer = ZarrWriter::create(zarr_out, meta, CHUNK as usize).map_err(|e| e.to_string())?;

    // DSP pipeline (filter + CAR + detect).
    let mut pcfg = PipelineConfig::extracellular(n_channels as usize, real_rate);
    pcfg.detector.calibration_samples =
        pcfg.detector.calibration_samples.min((total / 4).max(1) as u32);
    let mut pipe = Pipeline::new(pcfg);

    // Streaming spike sorter: assign each detected spike to a unit by matching
    // its filtered waveform snippet against learned templates. A low cosine
    // threshold tolerates the demo's short calibration / template warm-up.
    let sort_cfg = SorterConfig {
        match_threshold: 0.6,
        max_units: 16,
        ..SorterConfig::default()
    };
    let mut sorter = Sorter::new(
        n_channels as usize,
        SnippetWindow::default(),
        1,
        CHUNK as usize,
        sort_cfg,
        real_rate,
    );

    // Closed loop against a stim-capable emulator.
    let mut ecfg = SyntheticConfig::default();
    ecfg.max_channels = n_channels.max(1);
    ecfg.stim_capable = true;
    let mut device = SyntheticDevice::new(ecfg);
    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels: n_channels.max(1),
        sample_rate_milli_hz: (rate_hz * 1000.0).round() as u64,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: CHUNK,
    };
    device.open(&scfg).map_err(|e| e.to_string())?;
    let lcfg = ClosedLoopConfig {
        trigger: TriggerPolicy::EverySpike,
        template: StimTemplate {
            amplitude_uA: 50,
            ..StimTemplate::default()
        },
        targeting: StimTargeting::SpikingChannel,
        refractory_ns: 0,
        latency_capacity: 16384,
    };
    let mut closed = ClosedLoop::new(lcfg);

    let sample_period_ns = (1.0e9 / real_rate).round() as u64;
    let mut spikes: Vec<SpikeEvent> = Vec::new();
    let mut cursor = 0u64;
    let mut frames_in = 0u64;
    let mut frames_out = 0u64;
    let mut total_spikes = 0u64;

    // Hot-path allocation accounting: capacity the reusable buffers up front,
    // then assert no growth across the steady-state loop.
    let mut in_payload: Vec<u8> = Vec::with_capacity((CHUNK as usize) * n_channels as usize * 2);
    let mut out_payload: Vec<u8> = Vec::with_capacity((CHUNK as usize) * n_channels as usize * 2);
    spikes.reserve(4096);
    let in_cap0 = in_payload.capacity();
    let out_cap0 = out_payload.capacity();
    let mut hotpath_allocs = 0u64;

    while cursor < total {
        let count = ((total - cursor) as usize).min(CHUNK as usize);
        let interleaved = src
            .read_interleaved(cursor, count)
            .map_err(|e| e.to_string())?;
        in_payload.clear();
        for v in &interleaved {
            in_payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut header = make_i16_header(n_channels as u16, count as u32, 0);
        header.device_clock_ts = cursor;
        header.t_mono_ns = cursor.saturating_mul(sample_period_ns);
        let frame = AcquisitionFrame::new(&header, &in_payload).map_err(|e| e.to_string())?;
        frames_in += 1;

        spikes.clear();
        pipe.process_frame(&frame, &mut spikes).map_err(|e| e.to_string())?;
        total_spikes += spikes.len() as u64;

        // Persist the filtered/CAR'd traces.
        encode_buffer_i16(pipe.working_buffer(), n_channels as usize, count, &mut out_payload);
        let mut oh = make_i16_header(n_channels as u16, count as u32, 0);
        oh.device_clock_ts = cursor;
        oh.t_mono_ns = header.t_mono_ns;
        let oframe = AcquisitionFrame::new(&oh, &out_payload).map_err(|e| e.to_string())?;
        writer.on_frame(&oframe);
        frames_out += 1;

        // Closed loop on detected spikes.
        closed.on_spikes(&spikes, &mut device).map_err(|e| e.to_string())?;

        // Spike sort: feed the filtered/CAR'd working buffer + this chunk's
        // detections into the streaming template-matching sorter.
        sorter.push_chunk(pipe.working_buffer().as_slice(), count, cursor);
        sorter.assign_spikes(&spikes);

        // Steady-state allocation check (skip the first frame, which may grow
        // the spike vector once before it settles).
        if frames_in > 1 && (in_payload.capacity() != in_cap0 || out_payload.capacity() != out_cap0)
        {
            hotpath_allocs += 1;
        }

        cursor += count as u64;
    }
    writer.finish().map_err(|e| e.to_string())?;

    // Finalise the sort and persist it as a SpikeInterface-readable npz plus a
    // JSON sidecar, proving acquire -> filter -> detect -> SORT -> store.
    let sorting = sorter.finish();
    let sorting_npz = base.join("sorting.npz");
    let sorting_json = base.join("sorting.json");
    nsi_sort::npz::write_npz(&sorting, &sorting_npz).map_err(|e| e.to_string())?;
    sorting.write_json(&sorting_json).map_err(|e| e.to_string())?;

    let _ = writeln!(
        out,
        "processed {} samples/ch, detected {} spikes, issued {} stims, sorted into {} units",
        total,
        total_spikes,
        closed.fired(),
        sorting.n_units()
    );

    Ok(ProcessResult {
        frames_in,
        frames_out,
        spikes: total_spikes,
        loop_fired: closed.fired(),
        loop_accepted: closed.accepted(),
        latency: closed.latency(),
        hotpath_allocs,
        units_found: sorting.n_units(),
        sorted_spikes: sorting.total_spikes(),
        sorting_npz,
    })
}

/// A fan-out sink delivering each frame to two underlying sinks.
struct DualSink<'a> {
    a: &'a dyn nsi_core::device::FrameSink,
    b: &'a dyn nsi_core::device::FrameSink,
}

impl nsi_core::device::FrameSink for DualSink<'_> {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        self.a.on_frame(frame);
        self.b.on_frame(frame);
    }
    fn on_event(&self, event: &nsi_core::device::DeviceEvent) {
        self.a.on_event(event);
        self.b.on_event(event);
    }
}

/// Picks a unique working directory: `<--out or temp>/nsi-demo-<pid>-<nanos>`.
fn demo_dir(args: &DemoArgs) -> Result<PathBuf, String> {
    let root = args
        .out
        .clone()
        .unwrap_or_else(std::env::temp_dir);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok(root.join(format!("nsi-demo-{}-{}", std::process::id(), nanos)))
}

fn yn(b: bool) -> &'static str {
    if b {
        "OK"
    } else {
        "FAIL"
    }
}

/// Builds a bare interleaved-`i16` acquisition header.
fn make_i16_header(n_channels: u16, n_samples: u32, device_id: u32) -> AcquisitionFrameHeader {
    let mut h = AcquisitionFrameHeader::zeroed();
    h.frame_kind = FrameKind::Acquisition as u8;
    h.dtype = Dtype::I16 as u8;
    h.n_channels = n_channels;
    h.n_samples = n_samples;
    h.device_id = device_id;
    h
}

/// Re-encodes a channel-major `f32` working buffer into an interleaved-`i16`
/// payload (`dst` is cleared and refilled), saturating to the `i16` range.
fn encode_buffer_i16(
    buf: &nsi_dsp::ChunkBuffer,
    n_channels: usize,
    n_samples: usize,
    dst: &mut Vec<u8>,
) {
    dst.clear();
    let data = buf.as_slice();
    for s in 0..n_samples {
        for c in 0..n_channels {
            let v = data[c * n_samples + s];
            let q = v.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            dst.extend_from_slice(&q.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_runs_and_passes() {
        let dir = std::env::temp_dir().join(format!("nsi-demo-test-{}", std::process::id()));
        let args = DemoArgs {
            out: Some(dir.clone()),
            channels: 4,
            rate_hz: 30_000.0,
            frames: 20,
        };
        let mut buf: Vec<u8> = Vec::new();
        let r = run(&args, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(r.is_ok(), "demo failed: {text}");
        assert!(text.contains("RESULT: PASS"), "no PASS in:\n{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
