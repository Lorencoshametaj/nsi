//! `nsid run` — the unified end-to-end pipeline.
//!
//! Wires a source (`emu`, `file:PATH`, or a raw `bin:PATH`) through the
//! `nsi-runtime` lock-free
//! SPSC ring into a consumer that runs the requested `nsi-dsp` stages
//! (`filter`, `car`, `detect`), persists the processed traces to a
//! `nsi-store` sink (`zarr:PATH` or `oebin:PATH`), and — when `--closed-loop`
//! is set — drives a `nsi-loop` controller on detected spikes against a
//! stim-capable emulator, timing the spike-to-stim round trip.
//!
//! The source runs on its own thread (the acquisition lane); the DSP + sink +
//! loop run on the consumer thread, exactly mirroring how a real-time runtime
//! isolates the producer from the at-rest/closed-loop consumer.

use std::io::Write;
use std::thread;
use std::time::Instant;

use nsi_core::device::{FrameSink, NeuralDevice, OverflowPolicy, StreamConfig};
use nsi_core::frame::{AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameKind};
use nsi_core::version::Version;
use nsi_driver_emu::{SyntheticConfig, SyntheticDevice};
use nsi_driver_file::{FileReplayConfig, FileReplayDevice, RawGeometry};
use nsi_dsp::{Pipeline, PipelineConfig, SpikeEvent};
use nsi_loop::{ClosedLoop, ClosedLoopConfig, StimTargeting, StimTemplate, TriggerPolicy};
use nsi_runtime::spsc;
use nsi_store::{OpenEphysWriter, RecordingMeta, WriterSink, ZarrWriter};

use crate::args::{Format, RunArgs, SourceSpec};

/// One frame moving across the runtime ring: its 64-byte header plus an owned
/// interleaved-`i16` payload. Owned (not borrowed) so it can cross the thread
/// boundary; the per-frame `Box<[u8]>` is the only heap traffic on the lane.
struct RingFrame {
    header: AcquisitionFrameHeader,
    payload: Box<[u8]>,
}

/// Runs the `run` command.
pub fn run(args: &RunArgs, out: &mut dyn Write) -> Result<(), String> {
    // Resolve the stream geometry from the source.
    let (n_channels, rate_hz, total_frames) = source_geometry(args)?;
    let chunk = args.chunk.max(1);

    // Build the sink (writes the processed traces).
    let meta = RecordingMeta::new(n_channels, rate_hz);
    let writer: Box<dyn WriterSink> = match args.sink.format {
        Format::Zarr => Box::new(
            ZarrWriter::create(&args.sink.path, meta, chunk as usize).map_err(|e| e.to_string())?,
        ),
        Format::OpenEphys => {
            Box::new(OpenEphysWriter::create(&args.sink.path, meta).map_err(|e| e.to_string())?)
        }
    };

    // Build the DSP pipeline for the requested stages.
    let mut pcfg = PipelineConfig::extracellular(n_channels as usize, rate_hz);
    pcfg.low_hz = args.low_hz;
    pcfg.high_hz = args.high_hz;
    pcfg.apply_car = args.stages.car;
    pcfg.detector.k = args.k;
    // Keep calibration short enough to arm within a short CLI run.
    let est_total = if total_frames > 0 {
        total_frames * chunk as u64
    } else {
        args.frames.max(1) * chunk as u64
    };
    pcfg.detector.calibration_samples = pcfg
        .detector
        .calibration_samples
        .min((est_total / 4).max(1) as u32);
    let mut pipe = Pipeline::new(pcfg);

    // Optional closed loop with a stim-capable emulator effector.
    let mut loop_state = if args.closed_loop {
        Some(build_loop(args, n_channels)?)
    } else {
        None
    };

    // The runtime SPSC ring is the producer->consumer transport.
    let (tx, mut rx) = spsc::<RingFrame>(256);

    // Producer thread: drive the source, pushing frames onto the ring.
    let producer = spawn_producer(args, n_channels, rate_hz, chunk, tx);

    // Consumer: DSP -> sink (-> loop), draining until the producer finishes and
    // the ring empties.
    let sample_period_ns = if rate_hz > 0.0 {
        (1.0e9 / rate_hz).round() as u64
    } else {
        0
    };
    let mut spikes: Vec<SpikeEvent> = Vec::new();
    let mut frames_in: u64 = 0;
    let mut frames_out: u64 = 0;
    let mut total_spikes: u64 = 0;
    let mut out_payload: Vec<u8> = Vec::new();
    let t0 = Instant::now();

    loop {
        match rx.try_pop() {
            Some(mut rf) => {
                frames_in += 1;
                // Stamp a coherent common-timebase timestamp from the sample index.
                rf.header.t_mono_ns = rf.header.device_clock_ts.saturating_mul(sample_period_ns);

                let nch = rf.header.n_channels as usize;
                let nsm = rf.header.n_samples as usize;

                spikes.clear();
                let stored_payload: &[u8] = if args.stages.filter || args.stages.car {
                    // Run the pipeline; persist its filtered/CAR'd output.
                    let in_frame = AcquisitionFrame::new(&rf.header, &rf.payload)
                        .map_err(|e| e.to_string())?;
                    pipe.process_frame(&in_frame, &mut spikes)
                        .map_err(|e| e.to_string())?;
                    encode_buffer_i16(pipe.working_buffer(), nch, nsm, &mut out_payload);
                    &out_payload
                } else if args.stages.detect {
                    // Detect-only: run the pipeline (filter/car off) for spikes,
                    // persist the raw input unchanged.
                    let in_frame = AcquisitionFrame::new(&rf.header, &rf.payload)
                        .map_err(|e| e.to_string())?;
                    pipe.process_frame(&in_frame, &mut spikes)
                        .map_err(|e| e.to_string())?;
                    &rf.payload
                } else {
                    // No DSP: passthrough.
                    &rf.payload
                };
                total_spikes += spikes.len() as u64;

                // Persist the processed frame.
                let mut store_header = make_i16_header(nch as u16, nsm as u32, rf.header.device_id);
                store_header.seq = rf.header.seq;
                store_header.device_clock_ts = rf.header.device_clock_ts;
                store_header.t_mono_ns = rf.header.t_mono_ns;
                let store_frame =
                    AcquisitionFrame::new(&store_header, stored_payload).map_err(|e| e.to_string())?;
                writer.on_frame(&store_frame);
                frames_out += 1;

                // Closed loop on the detected spikes.
                if let Some(ls) = loop_state.as_mut() {
                    ls.loop_
                        .on_spikes(&spikes, &mut ls.device)
                        .map_err(|e| e.to_string())?;
                }
            }
            None => {
                if producer.is_finished() {
                    // Producer done; drain any remainder then stop.
                    if rx.try_pop().is_none() {
                        break;
                    }
                } else {
                    thread::yield_now();
                }
            }
        }
    }

    let prod_result = producer.join().map_err(|_| "producer thread panicked")?;
    prod_result?;
    let elapsed = t0.elapsed();
    writer.finish().map_err(|e| e.to_string())?;

    // Report.
    let samples = writer.samples_written();
    let secs = elapsed.as_secs_f64();
    let thru = if secs > 0.0 {
        samples as f64 * n_channels as f64 / secs
    } else {
        0.0
    };
    let _ = writeln!(
        out,
        "run: {} frames in, {} frames out, {} samples/ch -> {}",
        frames_in,
        frames_out,
        samples,
        args.sink.path.display()
    );
    let _ = writeln!(
        out,
        "throughput: {:.2} Msamp/s ({:.3} s wall), spikes detected: {}",
        thru / 1.0e6,
        secs,
        total_spikes
    );
    if let Some(ls) = loop_state {
        let s = ls.loop_.latency();
        let _ = writeln!(
            out,
            "closed loop: {} stims ({} accepted), latency ns min={} mean={} p99={} max={}",
            ls.loop_.fired(),
            ls.loop_.accepted(),
            s.min_ns,
            s.mean_ns,
            s.p99_ns,
            s.max_ns
        );
    }
    Ok(())
}

/// The closed-loop state bundle (controller + its effector device).
struct LoopState {
    loop_: ClosedLoop,
    device: SyntheticDevice,
}

#[allow(clippy::field_reassign_with_default)]
fn build_loop(args: &RunArgs, n_channels: u32) -> Result<LoopState, String> {
    let mut ecfg = SyntheticConfig::default();
    ecfg.max_channels = n_channels.max(1);
    ecfg.stim_capable = true;
    let mut device = SyntheticDevice::new(ecfg);
    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels: n_channels.max(1),
        sample_rate_milli_hz: (args.rate_hz * 1000.0).round() as u64,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: args.chunk.max(1),
    };
    device.open(&scfg).map_err(|e| e.to_string())?;
    let lcfg = ClosedLoopConfig {
        trigger: TriggerPolicy::EverySpike,
        template: StimTemplate {
            amplitude_uA: args.amp_ua,
            ..StimTemplate::default()
        },
        targeting: StimTargeting::SpikingChannel,
        refractory_ns: 0,
        latency_capacity: 8192,
    };
    Ok(LoopState {
        loop_: ClosedLoop::new(lcfg),
        device,
    })
}

/// Resolves `(n_channels, rate_hz, total_frames_hint)` from the source.
/// `total_frames_hint` is `0` for the emulator (frame count comes from args).
fn source_geometry(args: &RunArgs) -> Result<(u32, f64, u64), String> {
    match &args.source {
        SourceSpec::Emu => Ok((args.channels.max(1), args.rate_hz, 0)),
        SourceSpec::File(path) => file_geometry(path, args.chunk.max(1), None),
        SourceSpec::RawBin { path, channels, rate } => {
            file_geometry(path, args.chunk.max(1), raw_geometry(*channels, *rate))
        }
        // Live Intan: geometry comes from the args (the board confirms the rate
        // on connect). `0` frames hint => use the args budget for calibration.
        SourceSpec::Intan(_) => Ok((args.channels.max(1), args.rate_hz, 0)),
    }
}

/// Opens a file/raw recording to read its `(n_channels, rate_hz, frames_hint)`.
fn file_geometry(
    path: &std::path::Path,
    chunk: u32,
    geometry: Option<RawGeometry>,
) -> Result<(u32, f64, u64), String> {
    let mut fcfg = FileReplayConfig::new(path);
    fcfg.chunk_samples = chunk;
    fcfg.raw_geometry = geometry;
    let dev = FileReplayDevice::open_recording(fcfg).map_err(|e| e.to_string())?;
    let nch = dev.capabilities().max_channels;
    let rate = dev.clock().nominal_rate_milli_hz as f64 / 1000.0;
    let frames = dev.n_samples().div_ceil(chunk as u64);
    Ok((nch, rate, frames))
}

/// Builds an optional raw `(channels, rate)` geometry hint — `Some` only when
/// both flags are present (otherwise a same-stem sidecar supplies it).
fn raw_geometry(channels: Option<u32>, rate: Option<f64>) -> Option<RawGeometry> {
    match (channels, rate) {
        (Some(nc), Some(sr)) => Some(RawGeometry::new(nc, sr)),
        _ => None,
    }
}

/// Spawns the producer thread, returning its join handle. The thread drives the
/// source device and pushes every emitted frame (header + owned payload) onto
/// the SPSC ring, spin-yielding when the ring is full (backpressure).
fn spawn_producer(
    args: &RunArgs,
    n_channels: u32,
    rate_hz: f64,
    chunk: u32,
    mut tx: nsi_runtime::RingProducer<RingFrame>,
) -> ProducerHandle {
    // The producer owns its own copy of the parameters it needs.
    let source = args.source.clone();
    let frames = if args.frames == 0 { 100 } else { args.frames };
    let speed_milli = 0u64; // max speed for the CLI
    let handle = thread::spawn(move || -> Result<(), String> {
        match source {
            SourceSpec::Emu => produce_emu(n_channels, rate_hz, chunk, frames, &mut tx),
            SourceSpec::File(path) => produce_file(&path, chunk, speed_milli, None, &mut tx),
            SourceSpec::RawBin { path, channels, rate } => {
                produce_file(&path, chunk, speed_milli, raw_geometry(channels, rate), &mut tx)
            }
            SourceSpec::Intan(spec) => {
                produce_intan(&spec, n_channels, rate_hz, frames, &mut tx)
            }
        }
    });
    ProducerHandle(handle)
}

/// A producer thread handle that joins on drop-free explicit `join`.
struct ProducerHandle(thread::JoinHandle<Result<(), String>>);

impl ProducerHandle {
    fn is_finished(&self) -> bool {
        self.0.is_finished()
    }
    fn join(self) -> Result<Result<(), String>, ()> {
        self.0.join().map_err(|_| ())
    }
}

/// A sink that captures each frame into the ring (used inside the producer).
struct RingSink<'a> {
    tx: std::sync::Mutex<&'a mut nsi_runtime::RingProducer<RingFrame>>,
}

impl nsi_core::device::FrameSink for RingSink<'_> {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let rf = RingFrame {
            header: *frame.header(),
            payload: frame.payload().to_vec().into_boxed_slice(),
        };
        let mut guard = self.tx.lock().unwrap();
        let mut pending = rf;
        // Spin-yield until the ring accepts the frame (backpressure).
        loop {
            match guard.try_push(pending) {
                Ok(()) => break,
                Err(returned) => {
                    pending = returned;
                    thread::yield_now();
                }
            }
        }
    }
    fn on_event(&self, _event: &nsi_core::device::DeviceEvent) {}
}

#[allow(clippy::field_reassign_with_default)]
fn produce_emu(
    n_channels: u32,
    rate_hz: f64,
    chunk: u32,
    frames: u64,
    tx: &mut nsi_runtime::RingProducer<RingFrame>,
) -> Result<(), String> {
    let rate_milli = (rate_hz * 1000.0).round() as u64;
    // The emulator supplies a deterministic noise floor; we inject periodic
    // negative transients so the band-pass + detector has clear spikes to find
    // (a continuous tone would never cross a robust k*sigma threshold).
    let mut cfg = SyntheticConfig::default();
    cfg.max_channels = n_channels;
    cfg.sample_rates_milli_hz = vec![rate_milli];
    cfg.dtypes = vec![Dtype::I16];
    cfg.stim_capable = false;
    cfg.waveform.waveform = nsi_driver_emu::Waveform::Noise;
    cfg.waveform.noise_amplitude = 0.02;
    let noise: nsi_driver_emu::WaveformParams = cfg.waveform;
    let device_id = SyntheticConfig::default().device_id;

    let sink = RingSink {
        tx: std::sync::Mutex::new(tx),
    };
    let period: u64 = 600;
    let stagger: u64 = (period / n_channels.max(1) as u64).max(1);
    let spike_q: i16 = -12000;
    let noise_scale = i16::MAX as f64;
    let mut payload: Vec<u8> = Vec::with_capacity(chunk as usize * n_channels as usize * 2);
    let mut cursor: u64 = 0;
    for _ in 0..frames {
        payload.clear();
        for s in 0..chunk as usize {
            let abs = cursor + s as u64;
            for c in 0..n_channels {
                let is_spike = abs > 0 && abs % period == (c as u64 * stagger) % period;
                let q = if is_spike {
                    spike_q
                } else {
                    (noise.sample(c, abs, rate_hz) * noise_scale)
                        .round()
                        .clamp(i16::MIN as f64, i16::MAX as f64) as i16
                };
                payload.extend_from_slice(&q.to_le_bytes());
            }
        }
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = n_channels as u16;
        h.n_samples = chunk;
        h.device_id = device_id;
        h.seq = cursor / chunk as u64;
        h.device_clock_ts = cursor;
        let frame = AcquisitionFrame::new(&h, &payload).map_err(|e| e.to_string())?;
        sink.on_frame(&frame);
        cursor += chunk as u64;
    }
    Ok(())
}

fn produce_file(
    path: &std::path::Path,
    chunk: u32,
    speed_milli: u64,
    geometry: Option<RawGeometry>,
    tx: &mut nsi_runtime::RingProducer<RingFrame>,
) -> Result<(), String> {
    let mut fcfg = FileReplayConfig::new(path);
    fcfg.chunk_samples = chunk;
    fcfg.speed_milli = speed_milli;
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
    let sink = RingSink {
        tx: std::sync::Mutex::new(tx),
    };
    dev.start(&sink).map_err(|e| e.to_string())?;
    while dev.emit_next(&sink).map_err(|e| e.to_string())? {}
    dev.stop().map_err(|e| e.to_string())?;
    Ok(())
}

/// Drive a live Intan RHX device: connect over TCP and push each decoded block
/// onto the ring (via the counting RingSink) until `frames` blocks have arrived
/// or the data socket closes.
fn produce_intan(
    spec: &crate::args::IntanSpec,
    n_channels: u32,
    rate_hz: f64,
    frames: u64,
    tx: &mut nsi_runtime::RingProducer<RingFrame>,
) -> Result<(), String> {
    use nsi_driver_intan::{IntanRhxConfig, IntanRhxDevice};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    if n_channels == 0 {
        return Err("--channels must be >= 1 for the Intan source".to_string());
    }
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

    // A counting wrapper over the RingSink so the producer can run the
    // push-driven Intan reader thread to a frame budget / stream end.
    struct CountingRingSink<'a> {
        inner: RingSink<'a>,
        frames: AtomicU64,
        done: AtomicBool,
    }
    impl nsi_core::device::FrameSink for CountingRingSink<'_> {
        fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
            self.inner.on_frame(frame);
            self.frames.fetch_add(1, Ordering::SeqCst);
        }
        fn on_event(&self, event: &nsi_core::device::DeviceEvent) {
            if matches!(
                event,
                nsi_core::device::DeviceEvent::Stopped { .. }
                    | nsi_core::device::DeviceEvent::Error { .. }
            ) {
                self.done.store(true, Ordering::SeqCst);
            }
        }
    }

    let sink = CountingRingSink {
        inner: RingSink {
            tx: std::sync::Mutex::new(tx),
        },
        frames: AtomicU64::new(0),
        done: AtomicBool::new(false),
    };
    dev.start(&sink).map_err(|e| e.to_string())?;

    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if sink.done.load(Ordering::SeqCst) {
            break;
        }
        if frames != 0 && sink.frames.load(Ordering::SeqCst) >= frames {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    dev.stop().map_err(|e| e.to_string())?;
    Ok(())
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
    dst.reserve(n_channels * n_samples * 2);
    let data = buf.as_slice();
    for s in 0..n_samples {
        for c in 0..n_channels {
            let v = data[c * n_samples + s];
            let q = v.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            dst.extend_from_slice(&q.to_le_bytes());
        }
    }
}
