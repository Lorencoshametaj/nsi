//! End-to-end test: a byte-exact mock RHX server streams waveform data blocks
//! over real TCP sockets; [`IntanRhxDevice`] connects, decodes the wire bytes,
//! and delivers [`AcquisitionFrame`]s. We assert the decoded samples equal what
//! the mock encoded — a genuine round-trip through the real RHX wire format.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nsi_core::device::{DeviceEvent, FrameSink, NeuralDevice, StreamConfig};
use nsi_core::frame::{AcquisitionFrame, Dtype};

use nsi_driver_intan::mock::{probe_command, MockConfig, MockRhxServer};
use nsi_driver_intan::protocol::{sample_to_microvolts, FRAMES_PER_BLOCK};
use nsi_driver_intan::{IntanRhxConfig, IntanRhxDevice};

/// A recording sink: captures every frame's header fields and decoded i16
/// samples (interleaved) plus the event stream, behind a `Mutex` (test-only).
#[derive(Default)]
struct RecordingSink {
    inner: Mutex<Recorded>,
    started: AtomicBool,
}

#[derive(Default)]
struct Recorded {
    frames: u64,
    seqs: Vec<u64>,
    device_clock_ts: Vec<u64>,
    n_channels: Vec<u16>,
    samples: Vec<i16>,
    events: Vec<DeviceEvent>,
}

impl FrameSink for RecordingSink {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let h = frame.header();
        let mut r = self.inner.lock().unwrap();
        r.frames += 1;
        r.seqs.push(h.seq);
        r.device_clock_ts.push(h.device_clock_ts);
        r.n_channels.push(h.n_channels);
        for pair in frame.payload().chunks_exact(2) {
            r.samples.push(i16::from_le_bytes([pair[0], pair[1]]));
        }
    }
    fn on_event(&self, event: &DeviceEvent) {
        if matches!(event, DeviceEvent::Started { .. }) {
            self.started.store(true, Ordering::SeqCst);
        }
        self.inner.lock().unwrap().events.push(event.clone());
    }
}

/// Wait until `pred` holds or `timeout` elapses; returns whether it held.
fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if pred() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    pred()
}

fn open_started_device(
    n_channels: usize,
    blocks: u64,
    sample_fn: nsi_driver_intan::mock::SampleFn,
) -> (MockRhxServer, IntanRhxDevice, Arc<RecordingSink>) {
    let cfg = MockConfig {
        n_channels,
        blocks,
        sample_rate_hz: 30_000,
        sample_fn,
    };
    let server = MockRhxServer::start("127.0.0.1:0", "127.0.0.1:0", cfg).unwrap();

    let channels: Vec<String> = (0..n_channels).map(|i| format!("A-{i:03}")).collect();
    let mut dcfg = IntanRhxConfig::new(channels, 30_000);
    dcfg.host = server.command_addr().ip().to_string();
    dcfg.command_port = server.command_addr().port();
    dcfg.data_port = server.data_addr().port();

    let mut dev = IntanRhxDevice::new(dcfg);

    let mut scfg = StreamConfig::default();
    scfg.n_channels = n_channels as u32;
    scfg.dtype = Dtype::I16;
    scfg.sample_rate_milli_hz = 30_000 * 1000;
    dev.open(&scfg).unwrap();

    let sink = Arc::new(RecordingSink::default());
    (server, dev, sink)
}

/// Full round-trip: 4 channels, 3 blocks. Decoded samples must equal the mock's
/// encoded ramp; seq monotonic; channel count correct; device_clock_ts maps the
/// RHX per-block timestamp; clean stop.
#[test]
fn decodes_mock_blocks_byte_exact() {
    let n = 4usize;
    let blocks = 3u64;
    // Deterministic ramp: raw sample = (frame*7 + ch) mod 2^16.
    let sample_fn: nsi_driver_intan::mock::SampleFn =
        Arc::new(|frame, ch| ((frame.wrapping_mul(7) + ch as u64) % 65536) as u16);

    let (mut server, mut dev, sink) = open_started_device(n, blocks, sample_fn);

    // start() spawns the reader thread; it must deliver `blocks` frames.
    dev.start(sink.as_ref()).unwrap();

    let got_all = wait_until(Duration::from_secs(5), || {
        sink.inner.lock().unwrap().frames >= blocks
    });
    dev.stop().unwrap();
    server.stop();
    assert!(got_all, "did not receive all blocks in time");

    let r = sink.inner.lock().unwrap();
    assert!(sink.started.load(Ordering::SeqCst), "no Started event");
    assert_eq!(r.frames, blocks, "one frame per waveform block");

    // Channel count correct on every frame.
    assert!(r.n_channels.iter().all(|&c| c as usize == n));

    // seq monotonic 0..blocks.
    assert_eq!(r.seqs, (0..blocks).collect::<Vec<_>>());

    // device_clock_ts = RHX timestamp of frame 0 of each block = block*128.
    let expected_ts: Vec<u64> = (0..blocks).map(|b| b * FRAMES_PER_BLOCK as u64).collect();
    assert_eq!(r.device_clock_ts, expected_ts);

    // Byte-exact sample fidelity over the whole stream: decoded i16 bit pattern
    // equals the encoded u16 bit pattern (NSI payload reinterprets the cells).
    let total = blocks as usize * FRAMES_PER_BLOCK * n;
    assert_eq!(r.samples.len(), total);
    for b in 0..blocks as usize {
        for f in 0..FRAMES_PER_BLOCK {
            let abs_frame = (b * FRAMES_PER_BLOCK + f) as u64;
            for c in 0..n {
                let raw = ((abs_frame.wrapping_mul(7) + c as u64) % 65536) as u16;
                let idx = (b * FRAMES_PER_BLOCK + f) * n + c;
                assert_eq!(r.samples[idx] as u16, raw, "sample mismatch at {idx}");
            }
        }
    }

    // The very first sample (frame 0, ch 0) is raw 0 → midscale-relative µV.
    assert_eq!(sample_to_microvolts(0), 0.195 * (0 - 32768) as f64);
}

/// The command handshake the mock answers: `get sampleratehertz` returns the
/// advertised rate. Confirms the mock's command port behaves like RHX.
#[test]
fn mock_command_handshake_reports_rate() {
    let cfg = MockConfig::ramp(2, 1);
    let server = MockRhxServer::start("127.0.0.1:0", "127.0.0.1:0", cfg).unwrap();
    let rate = probe_command(server.command_addr()).unwrap();
    assert_eq!(rate, 30_000);
}

/// `open` rejects a mismatched channel count / dtype / sample rate, and
/// `stimulate` is unsupported (RHD acquisition-only).
#[test]
fn rejects_bad_config_and_stim() {
    let cfg = MockConfig::ramp(2, 1);
    let server = MockRhxServer::start("127.0.0.1:0", "127.0.0.1:0", cfg).unwrap();

    let channels: Vec<String> = vec!["A-000".into(), "A-001".into()];
    let mut dcfg = IntanRhxConfig::new(channels, 30_000);
    dcfg.host = server.command_addr().ip().to_string();
    dcfg.command_port = server.command_addr().port();
    dcfg.data_port = server.data_addr().port();
    let mut dev = IntanRhxDevice::new(dcfg);

    // Wrong channel count.
    let mut bad = StreamConfig::default();
    bad.n_channels = 4;
    bad.dtype = Dtype::I16;
    bad.sample_rate_milli_hz = 30_000 * 1000;
    assert!(matches!(
        dev.open(&bad),
        Err(nsi_core::error::NsiError::ConfigRejected(_))
    ));

    // Wrong dtype.
    let mut wrong_dtype = StreamConfig::default();
    wrong_dtype.n_channels = 2;
    wrong_dtype.dtype = Dtype::F32;
    wrong_dtype.sample_rate_milli_hz = 30_000 * 1000;
    assert!(matches!(
        dev.open(&wrong_dtype),
        Err(nsi_core::error::NsiError::ConfigRejected(_))
    ));

    // stimulate is unsupported on RHD.
    let sh = nsi_core::stim::StimulationCommandHeader::zeroed();
    let scmd = nsi_core::stim::StimulationCommand::new(&sh, &[]);
    assert!(matches!(
        dev.stimulate(&scmd),
        Err(nsi_core::error::NsiError::Unsupported(_))
    ));

    // capabilities reflect RHX: i16, includes 20/30 kHz.
    let caps = dev.capabilities();
    assert!(caps.dtypes.contains(&Dtype::I16));
    assert!(caps.sample_rates_milli_hz.contains(&(20_000 * 1000)));
    assert!(caps.sample_rates_milli_hz.contains(&(30_000 * 1000)));
    assert!(caps.stim.is_none());
}
