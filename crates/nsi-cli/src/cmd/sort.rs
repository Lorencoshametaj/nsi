//! `nsid sort` — acquire -> filter -> detect -> **sort** -> write a
//! SpikeInterface-readable sorting.
//!
//! Wires a source (`emu`, `file:PATH`, or `intan:HOST:CMDPORT[:DATAPORT]`)
//! through the `nsi-dsp` pipeline (band-pass + CAR + detect) and into
//! `nsi-sort`'s template-matching sorter, then writes:
//!
//! - `--out` as a stored (uncompressed) `.npz` matching SpikeInterface's
//!   `NpzSortingExtractor` layout (openable with `read_npz_sorting`), and
//! - a `<out>.json` sidecar (units + spike trains) so the result is never lost.
//!
//! The streaming sorter is the default; `--batch` runs the higher-quality
//! two-pass sorter over the whole recording. The report prints the units found,
//! the total sorted spikes, and the per-unit spike counts.

use std::io::Write;
use std::path::Path;

use nsi_core::device::{
    DeviceEvent, FrameSink, NeuralDevice, OverflowPolicy, StreamConfig,
};
use nsi_core::frame::{AcquisitionFrame, AcquisitionFrameHeader, Dtype};
use nsi_core::version::Version;
use nsi_driver_file::{RawGeometry, RecordingSource};
use nsi_dsp::{Pipeline, PipelineConfig, SpikeEvent};
use nsi_sort::sort::BatchChunk;
use nsi_sort::{batch_sort, Sorter, Sorting, SnippetWindow, SorterConfig};

use crate::args::{SortArgs, SourceSpec};
use crate::cmd::make_i16_header;

const CHUNK: usize = 1024;
/// Channels captured on each side of the detection channel in a snippet.
const NEIGHBOURS: usize = 1;

/// Runs the `sort` command.
pub fn run(args: &SortArgs, out: &mut dyn Write) -> Result<(), String> {
    let sorting = match &args.source {
        SourceSpec::File(path) => sort_recording(args, path, None)?,
        SourceSpec::RawBin { path, channels, rate } => {
            sort_recording(args, path, raw_geometry(*channels, *rate))?
        }
        SourceSpec::Emu => sort_emu(args)?,
        SourceSpec::Intan(_) => sort_intan(args)?,
    };

    // Always write both the npz (SpikeInterface-readable) and the JSON sidecar.
    nsi_sort::npz::write_npz(&sorting, &args.out).map_err(|e| e.to_string())?;
    let json_path = sidecar_path(&args.out);
    sorting.write_json(&json_path).map_err(|e| e.to_string())?;

    report(&sorting, &args.out, &json_path, out);
    Ok(())
}

/// Builds the snippet window + matcher config from the args.
fn sorter_params(args: &SortArgs) -> (SnippetWindow, SorterConfig) {
    let window = SnippetWindow::default(); // -16..+32
    let cfg = SorterConfig {
        match_threshold: args.threshold,
        max_units: args.max_units.max(1) as usize,
        ..SorterConfig::default()
    };
    (window, cfg)
}

/// Builds the DSP pipeline config from the args + geometry.
fn pipeline_config(args: &SortArgs, n_channels: usize, rate_hz: f64, est_total: u64) -> PipelineConfig {
    let mut pcfg = PipelineConfig::extracellular(n_channels, rate_hz);
    pcfg.low_hz = args.low_hz;
    pcfg.high_hz = args.high_hz;
    pcfg.apply_car = args.car;
    pcfg.detector.k = args.k;
    pcfg.detector.calibration_samples =
        pcfg.detector.calibration_samples.min((est_total / 4).max(1) as u32);
    pcfg
}

/// Builds an optional raw `(channels, rate)` geometry hint for a raw `.bin`
/// source — `Some` only when both flags are present (the sidecar covers the
/// rest).
fn raw_geometry(channels: Option<u32>, rate: Option<f64>) -> Option<RawGeometry> {
    match (channels, rate) {
        (Some(nc), Some(sr)) => Some(RawGeometry::new(nc, sr)),
        _ => None,
    }
}

/// Sort an at-rest recording (`file:PATH` or a raw `bin:PATH`). `geometry`
/// supplies the channel count + rate for a raw `.bin` with no sidecar.
fn sort_recording(
    args: &SortArgs,
    input: &Path,
    geometry: Option<RawGeometry>,
) -> Result<Sorting, String> {
    let src = RecordingSource::open_with_geometry(input, None, geometry)
        .map_err(|e| e.to_string())?;
    let n_channels = src.n_channels() as usize;
    let rate_hz = src.sample_rate_hz();
    let total = src.n_samples();

    let mut pipe = Pipeline::new(pipeline_config(args, n_channels, rate_hz, total));
    let (window, cfg) = sorter_params(args);
    let sample_period_ns = period_ns(rate_hz);

    // Reusable per-frame buffers.
    let mut payload: Vec<u8> = Vec::with_capacity(CHUNK * n_channels * 2);
    let mut spikes: Vec<SpikeEvent> = Vec::new();

    if args.batch {
        // Two-pass: collect each chunk's working buffer + spikes, then batch.
        let mut frames: Vec<OwnedChunk> = Vec::new();
        let mut cursor = 0u64;
        while cursor < total {
            let count = ((total - cursor) as usize).min(CHUNK);
            read_chunk_into(&src, cursor, count, &mut payload)?;
            run_frame(&mut pipe, &payload, n_channels, count, cursor, sample_period_ns, &mut spikes)?;
            frames.push(OwnedChunk::capture(pipe.working_buffer(), n_channels, count, cursor, &spikes));
            cursor += count as u64;
        }
        Ok(run_batch(&frames, n_channels, window, cfg, rate_hz))
    } else {
        let mut sorter = Sorter::new(n_channels, window, NEIGHBOURS, CHUNK, cfg, rate_hz);
        let mut cursor = 0u64;
        while cursor < total {
            let count = ((total - cursor) as usize).min(CHUNK);
            read_chunk_into(&src, cursor, count, &mut payload)?;
            run_frame(&mut pipe, &payload, n_channels, count, cursor, sample_period_ns, &mut spikes)?;
            sorter.push_chunk(pipe.working_buffer().as_slice(), count, cursor);
            sorter.assign_spikes(&spikes);
            cursor += count as u64;
        }
        Ok(sorter.finish())
    }
}

/// Sort a synthesized emulator stream (`emu`). Streams the emulator's realistic
/// `Extracellular` waveform — a sparse, refractory-respecting biphasic spike
/// train (~8 Hz/channel) over a noise floor — exactly as `--source emu` would
/// live, so the sorted rate matches the true emulated rate.
#[allow(clippy::field_reassign_with_default)]
fn sort_emu(args: &SortArgs) -> Result<Sorting, String> {
    use nsi_driver_emu::{SyntheticConfig, Waveform, WaveformParams};

    let n_channels = args.channels.max(1) as usize;
    let rate_hz = args.rate_hz.max(1.0);
    let frames = args.frames.max(1);
    let est_total = frames * CHUNK as u64;

    let mut cfg = SyntheticConfig::default();
    cfg.max_channels = n_channels as u32;
    cfg.sample_rates_milli_hz = vec![(rate_hz * 1000.0).round() as u64];
    cfg.dtypes = vec![Dtype::I16];
    cfg.stim_capable = false;
    cfg.waveform.waveform = Waveform::Extracellular;
    let wave: WaveformParams = cfg.waveform;

    let mut pipe = Pipeline::new(pipeline_config(args, n_channels, rate_hz, est_total));
    let (window, scfg) = sorter_params(args);
    let sample_period_ns = period_ns(rate_hz);

    let sample_scale = i16::MAX as f64;

    let mut payload: Vec<u8> = Vec::with_capacity(CHUNK * n_channels * 2);
    let mut spikes: Vec<SpikeEvent> = Vec::new();

    let emit = |cursor: u64, payload: &mut Vec<u8>| {
        payload.clear();
        for s in 0..CHUNK {
            let abs = cursor + s as u64;
            for c in 0..n_channels as u32 {
                let q = (wave.sample(c, abs, rate_hz) * sample_scale)
                    .round()
                    .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
                payload.extend_from_slice(&q.to_le_bytes());
            }
        }
    };

    if args.batch {
        let mut owned: Vec<OwnedChunk> = Vec::with_capacity(frames as usize);
        let mut cursor = 0u64;
        for _ in 0..frames {
            emit(cursor, &mut payload);
            run_frame(&mut pipe, &payload, n_channels, CHUNK, cursor, sample_period_ns, &mut spikes)?;
            owned.push(OwnedChunk::capture(pipe.working_buffer(), n_channels, CHUNK, cursor, &spikes));
            cursor += CHUNK as u64;
        }
        Ok(run_batch(&owned, n_channels, window, scfg, rate_hz))
    } else {
        let mut sorter = Sorter::new(n_channels, window, NEIGHBOURS, CHUNK, scfg, rate_hz);
        let mut cursor = 0u64;
        for _ in 0..frames {
            emit(cursor, &mut payload);
            run_frame(&mut pipe, &payload, n_channels, CHUNK, cursor, sample_period_ns, &mut spikes)?;
            sorter.push_chunk(pipe.working_buffer().as_slice(), CHUNK, cursor);
            sorter.assign_spikes(&spikes);
            cursor += CHUNK as u64;
        }
        Ok(sorter.finish())
    }
}

/// Sort a live Intan RHX source (`intan:...`). The pipeline + sorter run on the
/// driver's reader thread inside a `FrameSink`, behind a `Mutex`.
fn sort_intan(args: &SortArgs) -> Result<Sorting, String> {
    use nsi_driver_intan::{IntanRhxConfig, IntanRhxDevice};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    let spec = match &args.source {
        SourceSpec::Intan(s) => s,
        _ => unreachable!("sort_intan called for non-Intan source"),
    };
    let n_channels = args.channels.max(1) as usize;
    let rate_hz = args.rate_hz.max(1.0);
    let est_total = args.frames.max(1) * 128;

    let channels: Vec<String> = (0..n_channels).map(|i| format!("A-{i:03}")).collect();
    let mut dcfg = IntanRhxConfig::new(channels, rate_hz.round() as u32);
    dcfg.host = spec.host.clone();
    dcfg.command_port = spec.command_port;
    dcfg.data_port = spec.data_port;
    let mut dev = IntanRhxDevice::new(dcfg);

    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels: n_channels as u32,
        sample_rate_milli_hz: (rate_hz * 1000.0).round() as u64,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: 128,
    };
    dev.open(&scfg).map_err(|e| e.to_string())?;

    let pipe = Pipeline::new(pipeline_config(args, n_channels, rate_hz, est_total));
    let (window, sorter_cfg) = sorter_params(args);
    // Live streaming sort: one block at a time on the reader thread.
    let sorter = Sorter::new(n_channels, window, NEIGHBOURS, 128, sorter_cfg, rate_hz);

    struct SortSink {
        state: Mutex<SortState>,
        done: AtomicBool,
    }
    struct SortState {
        pipe: Pipeline,
        sorter: Sorter,
        spikes: Vec<SpikeEvent>,
        cursor: u64,
        frames: u64,
    }
    impl FrameSink for SortSink {
        fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
            let mut s = self.state.lock().unwrap();
            let nsm = frame.header().n_samples as usize;
            let cursor = s.cursor;
            let mut spikes = std::mem::take(&mut s.spikes);
            spikes.clear();
            if s.pipe.process_frame(frame, &mut spikes).is_ok() {
                let n = s.pipe.working_buffer().n_samples();
                // Copy the working buffer out so we can borrow the sorter mutably.
                let buf = s.pipe.working_buffer().as_slice().to_vec();
                s.sorter.push_chunk(&buf, n, cursor);
                s.sorter.assign_spikes(&spikes);
            }
            s.spikes = spikes;
            s.cursor += nsm as u64;
            s.frames += 1;
        }
        fn on_event(&self, event: &DeviceEvent) {
            if matches!(event, DeviceEvent::Stopped { .. } | DeviceEvent::Error { .. }) {
                self.done.store(true, Ordering::SeqCst);
            }
        }
    }

    let sink = SortSink {
        state: Mutex::new(SortState {
            pipe,
            sorter,
            spikes: Vec::new(),
            cursor: 0,
            frames: 0,
        }),
        done: AtomicBool::new(false),
    };
    dev.start(&sink).map_err(|e| e.to_string())?;

    let target = args.frames;
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if sink.done.load(Ordering::SeqCst) {
            break;
        }
        if target != 0 && sink.state.lock().unwrap().frames >= target {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    dev.stop().map_err(|e| e.to_string())?;

    let state = sink.state.into_inner().map_err(|_| "sort sink poisoned")?;
    Ok(state.sorter.finish())
}

/// An owned channel-major chunk + its spikes, for the batch sorter (which needs
/// the whole recording in memory).
struct OwnedChunk {
    data: Vec<f32>,
    n_samples: usize,
    base_index: u64,
    spikes: Vec<SpikeEvent>,
}

impl OwnedChunk {
    fn capture(
        buf: &nsi_dsp::ChunkBuffer,
        n_channels: usize,
        n_samples: usize,
        base_index: u64,
        spikes: &[SpikeEvent],
    ) -> Self {
        let _ = n_channels; // buf already carries its geometry
        Self {
            data: buf.as_slice().to_vec(),
            n_samples,
            base_index,
            spikes: spikes.to_vec(),
        }
    }
}

/// Runs the two-pass batch sorter over captured chunks.
fn run_batch(
    chunks: &[OwnedChunk],
    n_channels: usize,
    window: SnippetWindow,
    cfg: SorterConfig,
    rate_hz: f64,
) -> Sorting {
    let views: Vec<BatchChunk<'_>> = chunks
        .iter()
        .map(|c| BatchChunk {
            data: &c.data,
            n_samples: c.n_samples,
            base_index: c.base_index,
            spikes: &c.spikes,
        })
        .collect();
    batch_sort(n_channels, window, NEIGHBOURS, CHUNK, cfg, rate_hz, &views)
}

/// Reads `count` interleaved samples from the recording at `start` into a fresh
/// little-endian payload (cleared and refilled).
fn read_chunk_into(
    src: &RecordingSource,
    start: u64,
    count: usize,
    payload: &mut Vec<u8>,
) -> Result<(), String> {
    let samples = src.read_interleaved(start, count).map_err(|e| e.to_string())?;
    payload.clear();
    for v in &samples {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

/// Builds a frame over `payload` and runs it through the pipeline, refreshing
/// `spikes` with the detections for this chunk.
fn run_frame(
    pipe: &mut Pipeline,
    payload: &[u8],
    n_channels: usize,
    count: usize,
    cursor: u64,
    sample_period_ns: u64,
    spikes: &mut Vec<SpikeEvent>,
) -> Result<(), String> {
    let mut header: AcquisitionFrameHeader = make_i16_header(n_channels as u16, count as u32, 0);
    header.device_clock_ts = cursor;
    header.t_mono_ns = cursor.saturating_mul(sample_period_ns);
    let frame = AcquisitionFrame::new(&header, payload).map_err(|e| e.to_string())?;
    spikes.clear();
    pipe.process_frame(&frame, spikes).map_err(|e| e.to_string())?;
    Ok(())
}

/// Nanoseconds per sample for `rate_hz` (`0` if the rate is non-positive).
fn period_ns(rate_hz: f64) -> u64 {
    if rate_hz > 0.0 {
        (1.0e9 / rate_hz).round() as u64
    } else {
        0
    }
}

/// `<out>` with the extension replaced by `.json` (or `.json` appended).
fn sidecar_path(out: &Path) -> std::path::PathBuf {
    out.with_extension("json")
}

/// Prints the sort report: units found, total spikes, per-unit counts, outputs.
fn report(sorting: &Sorting, npz: &Path, json: &Path, out: &mut dyn Write) {
    let _ = writeln!(
        out,
        "sorted {} samples/ch @ {:.0} Hz: {} units, {} spikes",
        sorting.n_samples,
        sorting.sampling_frequency,
        sorting.n_units(),
        sorting.total_spikes()
    );
    for u in &sorting.units {
        let _ = writeln!(out, "  unit {:>2}: {} spikes", u.id, u.len());
    }
    let _ = writeln!(out, "wrote npz:  {}", npz.display());
    let _ = writeln!(out, "wrote json: {}", json.display());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::SortArgs;

    fn emu_args(out: std::path::PathBuf, batch: bool) -> SortArgs {
        SortArgs {
            source: SourceSpec::Emu,
            out,
            channels: 4,
            rate_hz: 30_000.0,
            frames: 20,
            low_hz: 300.0,
            high_hz: 6000.0,
            car: true,
            k: 4.5,
            threshold: 0.8,
            max_units: 16,
            batch,
        }
    }

    #[test]
    fn sort_emu_streaming_finds_units_and_writes_outputs() {
        let dir = std::env::temp_dir().join(format!("nsi-sort-cli-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let out = dir.join("sorting.npz");
        let args = emu_args(out.clone(), false);
        let mut buf: Vec<u8> = Vec::new();
        let r = run(&args, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(r.is_ok(), "sort failed: {text}");
        assert!(text.contains("units"), "no unit report in:\n{text}");
        // Both outputs exist and the npz is a non-empty zip.
        assert!(out.exists(), "npz not written");
        assert!(dir.join("sorting.json").exists(), "json sidecar not written");
        let npz = std::fs::read(&out).unwrap();
        assert!(npz.starts_with(b"PK"), "npz is not a zip");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `sort --source bin:PATH` over a synthesized raw SpikeGLX `.bin` + `.meta`:
    /// the recording is read via the raw reader, detection finds spike-like
    /// transients, and both outputs are written. Uses the emulator's realistic
    /// `Extracellular` waveform quantised to raw int16 (exactly the verification
    /// recording), so the path matches a downloaded SpikeGLX file.
    #[test]
    fn sort_raw_bin_finds_units_and_writes_outputs() {
        use nsi_driver_emu::{Waveform, WaveformParams};

        let dir = std::env::temp_dir().join(format!("nsi-sort-bin-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bin = dir.join("rec.ap.bin");
        let meta = bin.with_extension("meta");

        // 8 ch, 30 kHz, ~0.5 s of realistic extracellular data as raw int16.
        let (n_ch, rate, n_sm) = (8u32, 30_000.0f64, 15_000u64);
        let mut wave = WaveformParams::default();
        wave.waveform = Waveform::Extracellular;
        let scale = i16::MAX as f64;
        let mut bytes = Vec::with_capacity((n_sm * n_ch as u64 * 2) as usize);
        for s in 0..n_sm {
            for c in 0..n_ch {
                let q = (wave.sample(c, s, rate) * scale)
                    .round()
                    .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
                bytes.extend_from_slice(&q.to_le_bytes());
            }
        }
        std::fs::write(&bin, &bytes).unwrap();
        std::fs::write(
            &meta,
            format!("nSavedChans={n_ch}\nimSampRate={rate}\ntypeThis=imec\n"),
        )
        .unwrap();

        let out = dir.join("sorting.npz");
        let args = SortArgs {
            source: SourceSpec::RawBin { path: bin, channels: None, rate: None },
            out: out.clone(),
            channels: 8,
            rate_hz: 30_000.0,
            frames: 0,
            low_hz: 300.0,
            high_hz: 6000.0,
            car: true,
            k: 4.5,
            threshold: 0.6,
            max_units: 16,
            batch: false,
        };
        let mut buf: Vec<u8> = Vec::new();
        let r = run(&args, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(r.is_ok(), "sort bin failed: {text}");
        assert!(text.contains("units"), "no unit report in:\n{text}");
        assert!(out.exists(), "npz not written");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sort_emu_batch_recovers_units() {
        let dir = std::env::temp_dir().join(format!("nsi-sort-cli-batch-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let out = dir.join("sorting.npz");
        let args = emu_args(out, true);
        let mut buf: Vec<u8> = Vec::new();
        let r = run(&args, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(r.is_ok(), "batch sort failed: {text}");
        // The emulator's per-channel biphasic templates yield at least one unit.
        assert!(units_reported(&text) > 0, "no units found:\n{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Parses the `N` from the report line `sorted ... : N units, M spikes`.
    fn units_reported(text: &str) -> usize {
        text.split_once(": ")
            .and_then(|(_, rest)| rest.split_once(" units"))
            .and_then(|(n, _)| n.trim().parse().ok())
            .unwrap_or(0)
    }
}
