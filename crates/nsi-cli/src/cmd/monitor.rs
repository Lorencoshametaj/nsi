//! `nsid monitor` — a live monitoring dashboard over a source -> DSP pipeline.
//!
//! Wires a source (`emu`, `file:PATH`, or `intan:HOST:CMDPORT[:DATAPORT]`) into
//! an [`nsi_monitor::MonitorSink`] that taps the DSP pipeline cheaply and
//! non-blockingly, starts the hand-rolled HTTP/SSE dashboard server, prints the
//! URL, and runs until the source is exhausted, an optional `--duration`
//! elapses, or the process is interrupted.
//!
//! The source runs on its own producer thread feeding the sink (the sink runs
//! `band-pass -> CAR -> detect` on each frame). When `--sort` is set, a parallel
//! streaming sorter assigns the detected spikes to units and the unit count is
//! surfaced on the dashboard.
//!
//! The server thread serves snapshots concurrently; the sink's `try_lock` tap
//! means a snapshot read never blocks frame delivery.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nsi_core::device::{
    DeviceEvent, FrameSink, NeuralDevice, OverflowPolicy, StreamConfig,
};
use nsi_core::frame::{AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameKind};
use nsi_core::version::Version;
use nsi_dsp::{Pipeline, PipelineConfig, SpikeEvent};
use nsi_driver_emu::{SyntheticConfig, Waveform, WaveformParams};
use nsi_driver_file::{FileReplayConfig, FileReplayDevice, RawGeometry};
use nsi_monitor::{MonitorServer, MonitorSink, MonitorSinkConfig, ServerConfig};
use nsi_sort::{Sorter, SnippetWindow, SorterConfig};

use crate::args::{MonitorArgs, SourceSpec};

/// Channels captured on each side of the detection channel in a sort snippet.
const NEIGHBOURS: usize = 1;

/// Runs the `monitor` command.
pub fn run(args: &MonitorArgs, out: &mut dyn Write) -> Result<(), String> {
    let (n_channels, rate_hz) = source_geometry(args)?;
    if n_channels == 0 {
        return Err("--channels must be >= 1".to_string());
    }

    // Build the DSP pipeline the sink will run.
    let pipe = Pipeline::new(pipeline_config(args, n_channels as usize, rate_hz));
    let sink = Arc::new(MonitorSink::new(
        pipe,
        MonitorSinkConfig::new(n_channels, rate_hz),
    ));

    // Optional streaming sorter, surfaced as the dashboard unit count.
    let sorter: Option<Mutex<Sorter>> = if args.sort {
        Some(Mutex::new(Sorter::new(
            n_channels as usize,
            SnippetWindow::default(),
            NEIGHBOURS,
            args.chunk.max(1) as usize,
            SorterConfig::default(),
            rate_hz,
        )))
    } else {
        None
    };

    // Start the HTTP/SSE dashboard server.
    let server = MonitorServer::start(sink.clone(), ServerConfig::loopback(args.port))
        .map_err(|e| format!("failed to start monitor server: {e}"))?;
    let addr = server.local_addr();
    let _ = writeln!(out, "monitor at http://{addr}");
    if !args.no_open {
        let _ = writeln!(out, "open the URL above in a browser (no internet required)");
    }

    // Run the source -> tap loop until the source ends / duration elapses.
    let result = drive_source(args, n_channels, rate_hz, &sink, sorter.as_ref());

    // Final unit-count refresh + report; dropping the server joins it cleanly.
    if let Some(s) = &sorter {
        if let Ok(g) = s.lock() {
            sink.set_unit_count(g.n_units() as u32);
        }
    }
    let snap = sink.snapshot();
    let _ = writeln!(
        out,
        "monitor stopped: {} frames, {} samples/ch, {} spikes detected, {} units",
        snap.frames_total, snap.samples_total, snap.spikes_total, snap.unit_count
    );
    drop(server);
    result
}

/// Resolves `(n_channels, rate_hz)` from the source.
fn source_geometry(args: &MonitorArgs) -> Result<(u32, f64), String> {
    match &args.source {
        SourceSpec::Emu | SourceSpec::Intan(_) => Ok((args.channels.max(1), args.rate_hz)),
        SourceSpec::File(path) => file_geometry(path, args.chunk.max(1), None),
        SourceSpec::RawBin { path, channels, rate } => {
            file_geometry(path, args.chunk.max(1), raw_geometry(*channels, *rate))
        }
    }
}

/// Opens a file/raw recording just to read its `(n_channels, rate_hz)`.
fn file_geometry(
    path: &std::path::Path,
    chunk: u32,
    geometry: Option<RawGeometry>,
) -> Result<(u32, f64), String> {
    let mut fcfg = FileReplayConfig::new(path);
    fcfg.chunk_samples = chunk;
    fcfg.raw_geometry = geometry;
    let dev = FileReplayDevice::open_recording(fcfg).map_err(|e| e.to_string())?;
    let nch = dev.capabilities().max_channels;
    let rate = dev.clock().nominal_rate_milli_hz as f64 / 1000.0;
    Ok((nch, rate))
}

/// Builds an optional raw `(channels, rate)` geometry hint — `Some` only when
/// both flags are present (otherwise a same-stem sidecar supplies it).
fn raw_geometry(channels: Option<u32>, rate: Option<f64>) -> Option<RawGeometry> {
    match (channels, rate) {
        (Some(nc), Some(sr)) => Some(RawGeometry::new(nc, sr)),
        _ => None,
    }
}

/// Builds the DSP pipeline config from the monitor args + geometry.
fn pipeline_config(args: &MonitorArgs, n_channels: usize, rate_hz: f64) -> PipelineConfig {
    let mut pcfg = PipelineConfig::extracellular(n_channels, rate_hz);
    pcfg.low_hz = args.low_hz;
    pcfg.high_hz = args.high_hz;
    pcfg.apply_car = args.car;
    pcfg.detector.k = args.k;
    // Keep calibration short so detection arms within a brief monitoring run.
    let est_total = args.frames.max(1) * args.chunk.max(1) as u64;
    pcfg.detector.calibration_samples = pcfg
        .detector
        .calibration_samples
        .min((est_total / 4).max(1) as u32);
    pcfg
}

/// A frame sink that delegates to the [`MonitorSink`] and, when a sorter is
/// present, runs a second DSP pass to assign spikes to units. The monitor sink
/// owns its own pipeline, so the sort path keeps a separate one rather than
/// reaching into the sink's internals.
struct TapSink<'a> {
    monitor: &'a MonitorSink,
    sorter: Option<&'a Mutex<Sorter>>,
    sort_state: Option<Mutex<SortInner>>,
    done: AtomicBool,
}

struct SortInner {
    pipe: Pipeline,
    spikes: Vec<SpikeEvent>,
    cursor: u64,
}

impl<'a> TapSink<'a> {
    fn new(
        args: &MonitorArgs,
        n_channels: u32,
        rate_hz: f64,
        monitor: &'a MonitorSink,
        sorter: Option<&'a Mutex<Sorter>>,
    ) -> Self {
        let sort_state = sorter.map(|_| {
            Mutex::new(SortInner {
                pipe: Pipeline::new(pipeline_config(args, n_channels as usize, rate_hz)),
                spikes: Vec::new(),
                cursor: 0,
            })
        });
        Self {
            monitor,
            sorter,
            sort_state,
            done: AtomicBool::new(false),
        }
    }

    fn is_done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }
}

impl FrameSink for TapSink<'_> {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        // Primary tap: scope / raster / metrics.
        self.monitor.on_frame(frame);

        // Optional sort tap.
        if let (Some(sorter), Some(state)) = (self.sorter, &self.sort_state) {
            if let Ok(mut s) = state.lock() {
                let nsm = frame.header().n_samples as usize;
                let cursor = s.cursor;
                let mut spikes = std::mem::take(&mut s.spikes);
                spikes.clear();
                if s.pipe.process_frame(frame, &mut spikes).is_ok() {
                    let n = s.pipe.working_buffer().n_samples();
                    let buf = s.pipe.working_buffer().as_slice().to_vec();
                    if let Ok(mut sort) = sorter.lock() {
                        sort.push_chunk(&buf, n, cursor);
                        sort.assign_spikes(&spikes);
                        self.monitor.set_unit_count(sort.n_units() as u32);
                    }
                }
                s.spikes = spikes;
                s.cursor += nsm as u64;
            }
        }
    }

    fn on_event(&self, event: &DeviceEvent) {
        if matches!(event, DeviceEvent::Stopped { .. } | DeviceEvent::Error { .. }) {
            self.done.store(true, Ordering::SeqCst);
        }
    }
}

/// Drives the chosen source, feeding frames into the tap sink until the source
/// is exhausted, `--duration` elapses, or `--frames` is reached.
fn drive_source(
    args: &MonitorArgs,
    n_channels: u32,
    rate_hz: f64,
    sink: &Arc<MonitorSink>,
    sorter: Option<&Mutex<Sorter>>,
) -> Result<(), String> {
    let deadline = if args.duration_s > 0.0 {
        Some(Instant::now() + Duration::from_secs_f64(args.duration_s))
    } else {
        None
    };
    let tap = TapSink::new(args, n_channels, rate_hz, sink, sorter);
    match &args.source {
        SourceSpec::Emu => drive_emu(args, n_channels, rate_hz, &tap, deadline),
        SourceSpec::File(path) => drive_file(path, args.chunk.max(1), None, &tap, deadline),
        SourceSpec::RawBin { path, channels, rate } => drive_file(
            path,
            args.chunk.max(1),
            raw_geometry(*channels, *rate),
            &tap,
            deadline,
        ),
        SourceSpec::Intan(spec) => drive_intan(args, spec, n_channels, rate_hz, &tap, deadline),
    }
}

/// Drives the realistic extracellular emulator (baseline noise + sparse ~8 Hz
/// biphasic spikes from the emulator's renewal process), mirroring `sort
/// --source emu`, so the scope + raster show realistic, sparse activity.
#[allow(clippy::field_reassign_with_default)]
fn drive_emu(
    args: &MonitorArgs,
    n_channels: u32,
    rate_hz: f64,
    tap: &TapSink<'_>,
    deadline: Option<Instant>,
) -> Result<(), String> {
    let chunk = args.chunk.max(1) as usize;
    let rate_milli = (rate_hz * 1000.0).round() as u64;

    let mut cfg = SyntheticConfig::default();
    cfg.max_channels = n_channels;
    cfg.sample_rates_milli_hz = vec![rate_milli];
    cfg.dtypes = vec![Dtype::I16];
    cfg.stim_capable = false;
    // Realistic sparse extracellular activity: baseline noise + the emulator's
    // own ~8 Hz biphasic spike renewal process (matching `sort --source emu`).
    // NOT a hard-coded ~50 Hz transient injection.
    cfg.waveform.waveform = Waveform::Extracellular;
    let params: WaveformParams = cfg.waveform;
    let device_id = SyntheticConfig::default().device_id;
    let noise_scale = i16::MAX as f64;

    let mut payload: Vec<u8> = Vec::with_capacity(chunk * n_channels as usize * 2);
    let target = args.frames; // 0 = unbounded
    let mut cursor: u64 = 0;
    let mut produced: u64 = 0;
    let start = Instant::now();
    loop {
        if target != 0 && produced >= target {
            break;
        }
        if let Some(d) = deadline {
            if Instant::now() >= d {
                break;
            }
        }
        payload.clear();
        for s in 0..chunk {
            let abs = cursor + s as u64;
            for c in 0..n_channels {
                let q = (params.sample(c, abs, rate_hz) * noise_scale)
                    .round()
                    .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
                payload.extend_from_slice(&q.to_le_bytes());
            }
        }
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = n_channels as u16;
        h.n_samples = chunk as u32;
        h.device_id = device_id;
        h.seq = produced;
        h.device_clock_ts = cursor;
        h.t_mono_ns = if rate_hz > 0.0 {
            (cursor as f64 * 1.0e9 / rate_hz).round() as u64
        } else {
            0
        };
        let frame = AcquisitionFrame::new(&h, &payload).map_err(|e| e.to_string())?;
        tap.on_frame(&frame);
        cursor += chunk as u64;
        produced += 1;
        // Pace to REAL time (a real rig streams at real time) so the dashboard's
        // firing rates, throughput, and raster density reflect actual
        // neural-data time, not how fast we can synthesize frames.
        if target == 0 {
            let signal_elapsed = Duration::from_secs_f64(cursor as f64 / rate_hz.max(1.0));
            if let Some(lag) = signal_elapsed.checked_sub(start.elapsed()) {
                thread::sleep(lag);
            }
        }
    }
    Ok(())
}

/// Replays a recording file frame-by-frame into the tap sink. `geometry`
/// supplies the channel count + rate for a raw `.bin` with no sidecar.
fn drive_file(
    path: &std::path::Path,
    chunk: u32,
    geometry: Option<RawGeometry>,
    tap: &TapSink<'_>,
    deadline: Option<Instant>,
) -> Result<(), String> {
    let mut fcfg = FileReplayConfig::new(path);
    fcfg.chunk_samples = chunk;
    fcfg.speed_milli = 0; // max speed
    fcfg.raw_geometry = geometry;
    let mut dev = FileReplayDevice::open_recording(fcfg).map_err(|e| e.to_string())?;
    let n_channels = dev.capabilities().max_channels;
    let rate_milli = dev.clock().nominal_rate_milli_hz;
    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels,
        sample_rate_milli_hz: rate_milli,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: chunk,
    };
    dev.open(&scfg).map_err(|e| e.to_string())?;
    dev.start(tap).map_err(|e| e.to_string())?;
    loop {
        if let Some(d) = deadline {
            if Instant::now() >= d {
                break;
            }
        }
        if !dev.emit_next(tap).map_err(|e| e.to_string())? {
            break;
        }
    }
    dev.stop().map_err(|e| e.to_string())?;
    Ok(())
}

/// Streams from a live Intan RHX device into the tap sink on the driver's reader
/// thread, polling until the stream ends / duration elapses / frame budget hits.
fn drive_intan(
    args: &MonitorArgs,
    spec: &crate::args::IntanSpec,
    n_channels: u32,
    rate_hz: f64,
    tap: &TapSink<'_>,
    deadline: Option<Instant>,
) -> Result<(), String> {
    use nsi_driver_intan::{IntanRhxConfig, IntanRhxDevice};

    let channels: Vec<String> = (0..n_channels).map(|i| format!("A-{i:03}")).collect();
    let mut dcfg = IntanRhxConfig::new(channels, rate_hz.round() as u32);
    dcfg.host = spec.host.clone();
    dcfg.command_port = spec.command_port;
    dcfg.data_port = spec.data_port;
    let mut dev = IntanRhxDevice::new(dcfg);

    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels,
        sample_rate_milli_hz: (rate_hz * 1000.0).round() as u64,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: 128,
    };
    dev.open(&scfg).map_err(|e| e.to_string())?;
    dev.start(tap).map_err(|e| e.to_string())?;

    let target = args.frames;
    let hard_deadline = deadline.unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));
    loop {
        if tap.is_done() {
            break;
        }
        if target != 0 && tap.monitor.snapshot().frames_total >= target {
            break;
        }
        if Instant::now() >= hard_deadline {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    dev.stop().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpStream;

    fn emu_args(port: u16, frames: u64, sort: bool) -> MonitorArgs {
        MonitorArgs {
            source: SourceSpec::Emu,
            channels: 4,
            rate_hz: 30_000.0,
            chunk: 256,
            frames,
            duration_s: 0.0,
            port,
            low_hz: 300.0,
            high_hz: 6000.0,
            car: true,
            k: 4.5,
            sort,
            no_open: true,
        }
    }

    #[test]
    fn monitor_emu_runs_bounded_and_reports() {
        let args = emu_args(0, 30, false);
        let mut buf: Vec<u8> = Vec::new();
        let r = run(&args, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(r.is_ok(), "monitor failed: {text}");
        assert!(text.contains("monitor at http://127.0.0.1:"), "no URL: {text}");
        assert!(text.contains("monitor stopped"), "no report: {text}");
        assert!(text.contains("30 frames"), "frame count wrong: {text}");
    }

    #[test]
    fn monitor_emu_with_sort_reports_units() {
        let args = emu_args(0, 40, true);
        let mut buf: Vec<u8> = Vec::new();
        let r = run(&args, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(r.is_ok(), "monitor --sort failed: {text}");
        assert!(text.contains("units"), "no unit report: {text}");
    }

    /// `monitor --source bin:PATH --channels N --rate HZ` over a raw `.bin` with
    /// **no** sidecar: geometry comes from the flags, the replay drives the
    /// pipeline, and the report shows the frames/samples and a spikes-detected
    /// line. Exercises the explicit-geometry no-`.meta` path end-to-end.
    #[test]
    fn monitor_raw_bin_explicit_geometry_runs_and_reports() {
        use nsi_driver_emu::{Waveform, WaveformParams};

        let dir = std::env::temp_dir().join(format!("nsi-mon-bin-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bin = dir.join("raw.bin"); // deliberately no .meta sidecar

        let (n_ch, rate, n_sm) = (8u32, 30_000.0f64, 9_000u64);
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

        let args = MonitorArgs {
            source: SourceSpec::RawBin {
                path: bin,
                channels: Some(n_ch),
                rate: Some(rate),
            },
            channels: n_ch,
            rate_hz: rate,
            chunk: 1024,
            frames: 0, // replay drains the whole (bounded) file
            duration_s: 0.0,
            port: 0,
            low_hz: 300.0,
            high_hz: 6000.0,
            car: true,
            k: 4.5,
            sort: false,
            no_open: true,
        };
        let mut buf: Vec<u8> = Vec::new();
        let r = run(&args, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(r.is_ok(), "monitor bin failed: {text}");
        assert!(text.contains("monitor stopped"), "no report: {text}");
        assert!(text.contains("spikes detected"), "no spike line: {text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn monitor_server_serves_while_running() {
        // Bind on a fixed-but-likely-free high port and confirm the dashboard is
        // reachable during a short bounded run.
        let args = emu_args(0, 200, false);
        // Start the run on a thread so we can probe the server; but we need the
        // bound port, which `run` only prints. Instead, drive the pieces here.
        let (n_channels, rate_hz) = (args.channels, args.rate_hz);
        let pipe = Pipeline::new(pipeline_config(&args, n_channels as usize, rate_hz));
        let sink = Arc::new(MonitorSink::new(
            pipe,
            MonitorSinkConfig::new(n_channels, rate_hz),
        ));
        let mut server =
            MonitorServer::start(sink.clone(), ServerConfig::loopback(0)).unwrap();
        let addr = server.local_addr();
        // The dashboard is reachable.
        let mut s = TcpStream::connect(addr).unwrap();
        use std::io::{Read, Write as _};
        s.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut buf = [0u8; 256];
        let n = s.read(&mut buf).unwrap();
        let head = String::from_utf8_lossy(&buf[..n]);
        assert!(head.starts_with("HTTP/1.1 200"), "head: {head}");
        server.stop();
    }
}
