//! `nsid process` — run the DSP pipeline over a recording or a live Intan
//! source, reporting spikes.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use nsi_core::device::{
    DeviceEvent, FrameSink, NeuralDevice, OverflowPolicy, StreamConfig,
};
use nsi_core::frame::{AcquisitionFrame, Dtype};
use nsi_core::version::Version;
use nsi_dsp::{Pipeline, PipelineConfig, SpikeEvent};
use nsi_driver_file::RecordingSource;
use nsi_driver_intan::{IntanRhxConfig, IntanRhxDevice};

use crate::args::{ProcessArgs, ProcessSource};
use crate::cmd::make_i16_header;

const CHUNK: usize = 1024;

/// Runs the `process` command.
pub fn run(args: &ProcessArgs, out: &mut dyn Write) -> Result<(), String> {
    match &args.source {
        ProcessSource::Recording(path) => process_recording(args, path, out),
        ProcessSource::Intan(_) => process_intan(args, out),
    }
}

/// Process an at-rest recording: read interleaved chunks and run the pipeline.
fn process_recording(
    args: &ProcessArgs,
    input: &std::path::Path,
    out: &mut dyn Write,
) -> Result<(), String> {
    let src = RecordingSource::open(input, None).map_err(|e| e.to_string())?;
    let n_channels = src.n_channels();
    let rate_hz = src.sample_rate_hz();
    let total = src.n_samples();

    let mut pipe = build_pipeline(args, n_channels as usize, rate_hz, total);

    let mut spikes: Vec<SpikeEvent> = Vec::new();
    let mut found = 0u64;
    let mut cursor = 0u64;
    let mut payload: Vec<u8> = Vec::new();
    while cursor < total {
        let count = ((total - cursor) as usize).min(CHUNK);
        let samples = src
            .read_interleaved(cursor, count)
            .map_err(|e| e.to_string())?;
        payload.clear();
        for v in &samples {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut header = make_i16_header(n_channels as u16, count as u32, 0);
        header.device_clock_ts = cursor;
        header.t_mono_ns = if rate_hz > 0.0 {
            (cursor as f64 * 1.0e9 / rate_hz).round() as u64
        } else {
            0
        };
        let frame = AcquisitionFrame::new(&header, &payload).map_err(|e| e.to_string())?;
        spikes.clear();
        pipe.process_frame(&frame, &mut spikes)
            .map_err(|e| e.to_string())?;
        found += spikes.len() as u64;
        cursor += count as u64;
    }

    let _ = writeln!(
        out,
        "processed {} samples/ch ({} ch @ {:.0} Hz), detected {} spikes",
        total, n_channels, rate_hz, found
    );
    Ok(())
}

/// Process a live Intan RHX source: connect over TCP, decode waveform blocks,
/// and run the DSP pipeline on each block as it arrives.
fn process_intan(args: &ProcessArgs, out: &mut dyn Write) -> Result<(), String> {
    let spec = match &args.source {
        ProcessSource::Intan(s) => s,
        _ => unreachable!("process_intan called for non-Intan source"),
    };
    let n_channels = args.channels;
    if n_channels == 0 {
        return Err("--channels must be >= 1 for the Intan source".to_string());
    }
    let rate_milli = (args.rate_hz * 1000.0).round() as u64;

    let channels: Vec<String> = (0..n_channels).map(|i| format!("A-{i:03}")).collect();
    let mut dcfg = IntanRhxConfig::new(channels, args.rate_hz.round() as u32);
    dcfg.host = spec.host.clone();
    dcfg.command_port = spec.command_port;
    dcfg.data_port = spec.data_port;
    let mut dev = IntanRhxDevice::new(dcfg);

    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels,
        sample_rate_milli_hz: rate_milli,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: args.chunk_or_default(),
    };
    dev.open(&scfg).map_err(|e| e.to_string())?;

    // The pipeline runs on the driver's reader thread inside the sink, so it
    // lives behind a Mutex. `total` is unknown for a live stream; size the
    // calibration off the requested block budget.
    let est_total = args.frames.max(1) * 128;
    let pipe = Pipeline::new(pipeline_config(args, n_channels as usize, args.rate_hz, est_total));
    let sink = PipelineSink::new(pipe);

    dev.start(&sink).map_err(|e| e.to_string())?;

    let target = args.frames;
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if sink.is_done() {
            break;
        }
        if target != 0 && sink.frames() >= target {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    dev.stop().map_err(|e| e.to_string())?;

    let (frames, samples_per_ch, spikes) = sink.totals();
    let _ = writeln!(
        out,
        "processed {} samples/ch ({} blocks x {} ch @ {:.0} Hz) from intan:{}:{}:{}, detected {} spikes",
        samples_per_ch,
        frames,
        n_channels,
        args.rate_hz,
        spec.host,
        spec.command_port,
        spec.data_port,
        spikes
    );
    Ok(())
}

/// Builds the DSP pipeline from the process args + stream geometry.
fn build_pipeline(args: &ProcessArgs, n_channels: usize, rate_hz: f64, total: u64) -> Pipeline {
    Pipeline::new(pipeline_config(args, n_channels, rate_hz, total))
}

fn pipeline_config(args: &ProcessArgs, n_channels: usize, rate_hz: f64, total: u64) -> PipelineConfig {
    let mut pcfg = PipelineConfig::extracellular(n_channels, rate_hz);
    pcfg.low_hz = args.low_hz;
    pcfg.high_hz = args.high_hz;
    pcfg.apply_car = args.car;
    pcfg.detector.k = args.k;
    pcfg.detector.calibration_samples =
        pcfg.detector.calibration_samples.min(total as u32 / 4 + 1);
    pcfg
}

/// A sink that runs the DSP pipeline on each decoded Intan block on the driver's
/// reader thread, accumulating spike counts. The pipeline is per-channel
/// stateful, so it lives behind a `Mutex` (one block at a time, so no
/// contention on the hot path).
struct PipelineSink {
    state: Mutex<SinkState>,
    done: AtomicBool,
}

struct SinkState {
    pipe: Pipeline,
    spikes: Vec<SpikeEvent>,
    frames: u64,
    samples_per_ch: u64,
    total_spikes: u64,
}

impl PipelineSink {
    fn new(pipe: Pipeline) -> Self {
        Self {
            state: Mutex::new(SinkState {
                pipe,
                spikes: Vec::new(),
                frames: 0,
                samples_per_ch: 0,
                total_spikes: 0,
            }),
            done: AtomicBool::new(false),
        }
    }
    fn frames(&self) -> u64 {
        self.state.lock().unwrap().frames
    }
    fn is_done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }
    fn totals(&self) -> (u64, u64, u64) {
        let s = self.state.lock().unwrap();
        (s.frames, s.samples_per_ch, s.total_spikes)
    }
}

impl FrameSink for PipelineSink {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let mut s = self.state.lock().unwrap();
        // Reuse the spike scratch across blocks without aliasing `s.pipe`.
        let mut scratch = std::mem::take(&mut s.spikes);
        scratch.clear();
        if s.pipe.process_frame(frame, &mut scratch).is_ok() {
            s.total_spikes += scratch.len() as u64;
        }
        s.spikes = scratch;
        s.frames += 1;
        s.samples_per_ch += frame.header().n_samples as u64;
    }
    fn on_event(&self, event: &DeviceEvent) {
        if matches!(event, DeviceEvent::Stopped { .. } | DeviceEvent::Error { .. }) {
            self.done.store(true, Ordering::SeqCst);
        }
    }
}

impl ProcessArgs {
    /// Chunk size for the live Intan stream config (decoded block length is
    /// fixed at 128 frames; this is only the advertised stream hint).
    fn chunk_or_default(&self) -> u32 {
        128
    }
}
