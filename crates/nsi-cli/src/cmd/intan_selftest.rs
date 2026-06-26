//! `nsid intan-selftest` — a hardware-free, end-to-end proof of the **real**
//! Intan RHX driver path.
//!
//! This subcommand exercises the entire real-driver pipeline with no physical
//! board and no external data:
//!
//! 1. **Spin the in-crate mock RHX server** ([`nsi_driver_intan::MockRhxServer`])
//!    in-process on ephemeral TCP ports. The mock answers the RHX command
//!    handshake and streams byte-exact waveform data blocks (magic `0x2ef07a08`,
//!    128 frames/block, `uint32` timestamp + `uint16`/channel samples,
//!    little-endian, `0.195 µV/LSB`) — the same wire format documented in
//!    `nsi_driver_intan::protocol`.
//! 2. **Point the real [`IntanRhxDevice`] at it** over real `TcpStream`s. The
//!    driver performs the actual command handshake, connects the data socket,
//!    and decodes the wire bytes on its reader thread — no stubs.
//! 3. **Run the decoded frames through `nsi-dsp`** (band-pass + CAR + spike
//!    detection) and **persist** the filtered traces to a `nsi-store` Zarr v2
//!    store.
//! 4. **Read the Zarr store back** and print a PASS/FAIL report: frames,
//!    samples, spikes detected, and a round-trip check.
//!
//! The mock injects periodic, per-channel-staggered negative transients on top
//! of a midscale (0 µV) baseline so the band-pass + detector has unmistakable
//! events to find, proving the whole path carries real signal end-to-end.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nsi_core::device::{DeviceEvent, FrameSink, NeuralDevice, OverflowPolicy, StreamConfig};
use nsi_core::frame::{AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameKind};
use nsi_core::version::Version;
use nsi_dsp::{Pipeline, PipelineConfig, SpikeEvent};
use nsi_driver_intan::protocol::{microvolts_to_sample, sample_to_microvolts, FRAMES_PER_BLOCK};
use nsi_driver_intan::{IntanRhxConfig, IntanRhxDevice, MockConfig, MockRhxServer};
use nsi_store::{RecordingMeta, WriterSink, ZarrReader, ZarrWriter};

use crate::args::IntanSelftestArgs;

const CHUNK: u32 = FRAMES_PER_BLOCK as u32;

/// Runs the `intan-selftest` command.
pub fn run(args: &IntanSelftestArgs, out: &mut dyn Write) -> Result<(), String> {
    let n_channels = args.channels.max(1);
    let rate_hz = args.rate_hz.max(1.0);
    let blocks = args.blocks.max(1);
    let rate = rate_hz.round() as u32;

    let base = selftest_dir(args)?;
    std::fs::create_dir_all(&base).map_err(|_| "cannot create selftest dir")?;
    let zarr_out = base.join("intan_selftest.zarr");

    let _ = writeln!(out, "== nsid intan-selftest ==");
    let _ = writeln!(out, "workdir: {}", base.display());
    let _ = writeln!(
        out,
        "config: {} ch @ {} Hz, {} waveform blocks x {} frames",
        n_channels, rate, blocks, FRAMES_PER_BLOCK
    );

    // ---- Stage 0: signal model the mock will encode ----------------------
    // Baseline is midscale (0 µV). Inject a sharp negative transient on each
    // channel every `period` frames, staggered per channel so CAR cannot cancel
    // them as a shared signal. The mock turns this into byte-exact wire blocks
    // via the real encoder; the driver decodes the bytes independently.
    let spike_uv: f64 = -2400.0; // well below any robust k*sigma threshold
    let period: u64 = 200; // ~150 Hz firing at 30 kHz
    let stagger: u64 = (period / n_channels as u64).max(1);
    let nch = n_channels as usize;
    let sample_fn: nsi_driver_intan::mock::SampleFn = Arc::new(move |frame, ch| {
        let is_spike = frame > 0 && frame % period == (ch as u64 * stagger) % period;
        let uv = if is_spike { spike_uv } else { 0.0 };
        microvolts_to_sample(uv)
    });

    // ---- Stage 1: start the in-process mock RHX server -------------------
    let mock_cfg = MockConfig {
        n_channels: nch,
        blocks,
        sample_rate_hz: rate,
        sample_fn,
    };
    let mut server = MockRhxServer::start("127.0.0.1:0", "127.0.0.1:0", mock_cfg)
        .map_err(|e| e.to_string())?;
    let cmd_addr = server.command_addr();
    let data_addr = server.data_addr();
    let _ = writeln!(
        out,
        "-- stage 1: mock RHX server up (cmd {} / data {}) --",
        cmd_addr, data_addr
    );

    // ---- Stage 2: point the REAL driver at the mock ----------------------
    let channels: Vec<String> = (0..nch).map(|i| format!("A-{i:03}")).collect();
    let mut dcfg = IntanRhxConfig::new(channels, rate);
    dcfg.host = cmd_addr.ip().to_string();
    dcfg.command_port = cmd_addr.port();
    dcfg.data_port = data_addr.port();
    let mut dev = IntanRhxDevice::new(dcfg);

    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels,
        sample_rate_milli_hz: (rate as u64) * 1000,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: CHUNK,
    };
    dev.open(&scfg).map_err(|e| e.to_string())?;
    let _ = writeln!(
        out,
        "-- stage 2: driver handshake OK (sample rate confirmed at {} Hz) --",
        rate
    );

    // ---- Stage 3: driver -> DSP (bandpass+CAR+detect) -> Zarr ------------
    let meta = RecordingMeta::from_descriptor(dev.descriptor(), n_channels, rate_hz);
    let writer = ZarrWriter::create(&zarr_out, meta, CHUNK as usize).map_err(|e| e.to_string())?;

    let mut pcfg = PipelineConfig::extracellular(nch, rate_hz);
    // Calibrate the detector quickly within this short run.
    let est_total = blocks * FRAMES_PER_BLOCK as u64;
    pcfg.detector.calibration_samples =
        pcfg.detector.calibration_samples.min((est_total / 4).max(1) as u32);
    let pipe = Pipeline::new(pcfg);

    let sink = ProcessingSink::new(pipe, &writer, nch);
    dev.start(&sink).map_err(|e| e.to_string())?;

    // Drain until all blocks arrive (the mock closes the data socket after
    // `blocks`), or a safety deadline trips.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if sink.is_done() || sink.frames() >= blocks {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    dev.stop().map_err(|e| e.to_string())?;
    server.stop();

    let totals = sink.totals();
    writer.finish().map_err(|e| e.to_string())?;
    let _ = writeln!(
        out,
        "-- stage 3: driver -> bandpass+CAR+detect -> Zarr --"
    );
    let _ = writeln!(
        out,
        "frames decoded: {}   samples/ch: {}   spikes detected: {}",
        totals.frames, totals.samples_per_ch, totals.spikes
    );

    // ---- Stage 4: read the Zarr store back + verify ----------------------
    let zr = ZarrReader::open(&zarr_out).map_err(|e| e.to_string())?;
    let read_samples = zr.n_samples();
    let read_channels = zr.n_channels();
    let read_rate = zr.sample_rate_hz();
    let interleaved = zr
        .read_interleaved(0, read_samples as usize)
        .map_err(|e| e.to_string())?;
    let out_bytes = interleaved.len() * 2;

    let expected_samples = blocks * FRAMES_PER_BLOCK as u64;
    let frames_ok = totals.frames == blocks;
    let samples_ok = read_samples == expected_samples && read_samples > 0;
    let channels_ok = read_channels == n_channels && (read_rate - rate_hz).abs() < 1.0;
    let spikes_ok = totals.spikes > 0;
    // µV scaling sanity: midscale decodes to 0 µV, one LSB above is +0.195 µV.
    let scaling_ok = sample_to_microvolts(32768) == 0.0
        && (sample_to_microvolts(32769) - 0.195).abs() < 1e-9;
    let pass = frames_ok && samples_ok && channels_ok && spikes_ok && scaling_ok;

    let _ = writeln!(out, "-- stage 4: read-back + verify --");
    let _ = writeln!(
        out,
        "output store: {} ch @ {:.0} Hz, {} samples/ch, {} bytes (Zarr v2, <i2)",
        read_channels, read_rate, read_samples, out_bytes
    );
    let _ = writeln!(
        out,
        "checks: frames={} samples={} geometry={} spikes>0={} uV-scaling={}",
        yn(frames_ok),
        yn(samples_ok),
        yn(channels_ok),
        yn(spikes_ok),
        yn(scaling_ok)
    );
    let _ = writeln!(out, "RESULT: {}", if pass { "PASS" } else { "FAIL" });

    if pass {
        Ok(())
    } else {
        Err("intan-selftest verification FAILED".to_string())
    }
}

/// Totals reported after the run.
#[derive(Clone, Copy)]
struct Totals {
    frames: u64,
    samples_per_ch: u64,
    spikes: u64,
}

/// The FrameSink the driver delivers decoded blocks to: it runs the DSP pipeline
/// (band-pass + CAR + detect) and persists the filtered traces to the Zarr
/// writer. Runs on the driver's reader thread, so it is `Sync` and serialises
/// its mutable state behind a `Mutex` (one block at a time — no hot-path
/// contention because the driver delivers blocks serially).
struct ProcessingSink<'a> {
    state: Mutex<SinkState<'a>>,
    done: AtomicBool,
}

struct SinkState<'a> {
    pipe: Pipeline,
    writer: &'a ZarrWriter,
    n_channels: usize,
    spikes: Vec<SpikeEvent>,
    out_payload: Vec<u8>,
    frames: u64,
    samples_per_ch: u64,
    total_spikes: u64,
}

impl<'a> ProcessingSink<'a> {
    fn new(pipe: Pipeline, writer: &'a ZarrWriter, n_channels: usize) -> Self {
        Self {
            state: Mutex::new(SinkState {
                pipe,
                writer,
                n_channels,
                spikes: Vec::new(),
                out_payload: Vec::new(),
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
    fn totals(&self) -> Totals {
        let s = self.state.lock().unwrap();
        Totals {
            frames: s.frames,
            samples_per_ch: s.samples_per_ch,
            spikes: s.total_spikes,
        }
    }
}

impl FrameSink for ProcessingSink<'_> {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let mut s = self.state.lock().unwrap();
        let n_samples = frame.header().n_samples as usize;
        let nch = s.n_channels;

        let mut scratch = std::mem::take(&mut s.spikes);
        scratch.clear();
        if s.pipe.process_frame(frame, &mut scratch).is_ok() {
            s.total_spikes += scratch.len() as u64;
        }
        s.spikes = scratch;

        // Persist the filtered/CAR'd traces (channel-major f32 -> interleaved i16).
        let mut out_payload = std::mem::take(&mut s.out_payload);
        encode_buffer_i16(s.pipe.working_buffer(), nch, n_samples, &mut out_payload);
        let mut oh = make_i16_header(nch as u16, n_samples as u32, frame.header().device_id);
        oh.seq = frame.header().seq;
        oh.device_clock_ts = frame.header().device_clock_ts;
        oh.t_mono_ns = frame.header().t_mono_ns;
        if let Ok(oframe) = AcquisitionFrame::new(&oh, &out_payload) {
            s.writer.on_frame(&oframe);
        }
        s.out_payload = out_payload;

        s.frames += 1;
        s.samples_per_ch += n_samples as u64;
    }
    fn on_event(&self, event: &DeviceEvent) {
        if matches!(event, DeviceEvent::Stopped { .. } | DeviceEvent::Error { .. }) {
            self.done.store(true, Ordering::SeqCst);
        }
    }
}

/// Picks a unique working directory: `<--out or temp>/nsi-intan-selftest-<pid>-<nanos>`.
fn selftest_dir(args: &IntanSelftestArgs) -> Result<PathBuf, String> {
    let root = args.out.clone().unwrap_or_else(std::env::temp_dir);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok(root.join(format!("nsi-intan-selftest-{}-{}", std::process::id(), nanos)))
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
/// payload (`dst` cleared and refilled), saturating to the `i16` range.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selftest_runs_and_passes() {
        let dir = std::env::temp_dir().join(format!("nsi-intan-selftest-test-{}", std::process::id()));
        let args = IntanSelftestArgs {
            out: Some(dir.clone()),
            channels: 8,
            rate_hz: 30_000.0,
            blocks: 24,
        };
        let mut buf: Vec<u8> = Vec::new();
        let r = run(&args, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(r.is_ok(), "intan-selftest failed:\n{text}");
        assert!(text.contains("RESULT: PASS"), "no PASS in:\n{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
