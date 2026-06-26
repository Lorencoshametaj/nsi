//! The real-hardware [`IntanRhxDevice`] — an NSI [`NeuralDevice`] over RHX TCP.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use nsi_core::clock::{ClockInfo, ClockSource};
use nsi_core::device::{
    Capabilities, DeviceDescriptor, DeviceEvent, Electrode, Features, FrameSink, Geometry,
    NeuralDevice, Position3D, StreamConfig,
};
use nsi_core::error::{NsiError, Result};
use nsi_core::frame::{
    AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameKind, SYNC_UNCERTAINTY_EXACT,
};
use nsi_core::stim::{StimAck, StimulationCommand};
use nsi_core::version::Version;

use crate::protocol::{
    self, block_bytes, decode_block, DEFAULT_COMMAND_PORT, DEFAULT_DATA_PORT, FRAMES_PER_BLOCK,
};

/// Clock domain owned by an Intan device.
const INTAN_DOMAIN_ID: u16 = 0;
/// Stream id handed out on `open`.
const INTAN_STREAM_ID: u32 = 1;
/// Default device id stamped into the descriptor / frame headers.
const DEFAULT_DEVICE_ID: u32 = 0x1274_0001; // "Intan" mnemonic.

/// Configuration for connecting to a running RHX instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntanRhxConfig {
    /// RHX host (the machine running the RHX acquisition software).
    pub host: String,
    /// RHX text command port (RHX default `5000`).
    pub command_port: u16,
    /// RHX binary waveform-data port (the `TCPWaveformDataSocket`, default `5001`).
    pub data_port: u16,
    /// Amplifier channels to enable for TCP output, by RHX native name
    /// (e.g. `"A-000"`). The decoded frame's channel order matches this list.
    pub channels: Vec<String>,
    /// Requested sample rate, hertz (RHX supports 1000..=30000; RHD typically
    /// 20000 or 30000).
    pub sample_rate_hz: u32,
    /// Device id stamped into the descriptor and frame headers.
    pub device_id: u32,
    /// Whether the connected controller is an RHS stim/record controller. RHD
    /// (the default) cannot stimulate; RHS stim is a later extension.
    pub is_stim_capable: bool,
}

impl IntanRhxConfig {
    /// A config for a local RHX on the default ports, streaming `channels` at
    /// `sample_rate_hz`.
    #[must_use]
    pub fn new(channels: Vec<String>, sample_rate_hz: u32) -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            command_port: DEFAULT_COMMAND_PORT,
            data_port: DEFAULT_DATA_PORT,
            channels,
            sample_rate_hz,
            device_id: DEFAULT_DEVICE_ID,
            is_stim_capable: false,
        }
    }

    /// Number of enabled channels.
    #[must_use]
    pub fn n_channels(&self) -> usize {
        self.channels.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Created,
    Opened,
    Started,
}

/// A [`NeuralDevice`] that talks to Intan RHX over TCP.
///
/// `open` connects to the RHX **command** port, negotiates the sample rate,
/// clears any prior data outputs, enables wideband TCP output on the configured
/// channels, and arms the waveform-data socket. `start` connects to the
/// **waveform-data** port, sends `set runmode run`, and spawns a reader thread
/// that pulls byte-exact waveform data blocks, decodes them with
/// [`crate::protocol::decode_block`], and delivers borrowed
/// [`AcquisitionFrame`]s (one per 128-frame block) to the [`FrameSink`]. `stop`
/// halts the reader and sends `set runmode stop`.
pub struct IntanRhxDevice {
    config: IntanRhxConfig,
    descriptor: DeviceDescriptor,
    capabilities: Capabilities,
    state: State,

    /// The text command connection, held open across the run for `start`/`stop`.
    command: Option<TcpStream>,

    /// Reader-thread control + handle (live only between `start` and `stop`).
    running: Arc<AtomicBool>,
    reader: Option<JoinHandle<()>>,
}

impl IntanRhxDevice {
    /// Builds a device from `config` without connecting. The TCP handshake
    /// happens in [`open`](NeuralDevice::open).
    #[must_use]
    pub fn new(config: IntanRhxConfig) -> Self {
        let n = config.n_channels() as u32;
        let descriptor = DeviceDescriptor {
            device_id: config.device_id,
            vendor: "intan".to_string(),
            model: "RHX".to_string(),
            serial: "RHX-TCP".to_string(),
            version: Version::CORE_V0,
            geometry: Self::linear_geometry(n),
        };
        let capabilities = Capabilities {
            core_version: Version::CORE_V0,
            // RHX RHD systems scale to 1024 amplifier channels.
            max_channels: 1024,
            // RHX amplifier sample rates (Hz × 1000). RHD offers the full ladder;
            // 20/30 kHz are the common high-rate modes called out in the spec.
            sample_rates_milli_hz: vec![
                1_000_000, 1_250_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000, 3_333_333,
                4_000_000, 5_000_000, 6_250_000, 8_000_000, 10_000_000, 12_500_000, 15_000_000,
                20_000_000, 25_000_000, 30_000_000,
            ],
            dtypes: vec![Dtype::I16],
            stim: None, // RHD: acquisition only. RHS stim is a later extension.
            clock_sources: vec![ClockSource::DeviceFree],
            features: Features::EMPTY,
            extensions: Vec::new(),
        };
        Self {
            config,
            descriptor,
            capabilities,
            state: State::Created,
            command: None,
            running: Arc::new(AtomicBool::new(false)),
            reader: None,
        }
    }

    /// The active configuration.
    #[must_use]
    pub fn config(&self) -> &IntanRhxConfig {
        &self.config
    }

    /// A trivial linear geometry: `n` contacts at 20 µm pitch, identity map.
    fn linear_geometry(n: u32) -> Geometry {
        let mut electrodes = Vec::with_capacity(n as usize);
        let mut channel_map = Vec::with_capacity(n as usize);
        for i in 0..n {
            electrodes.push(Electrode {
                contact_id: i,
                position: Position3D {
                    x: 0.0,
                    y: i as f32 * 20.0,
                    z: 0.0,
                },
                shank: 0,
                well: 0,
            });
            channel_map.push(i);
        }
        Geometry {
            electrodes,
            channel_map,
        }
    }

    /// Connect a TCP stream to `host:port`, mapping failures to [`NsiError::Io`].
    fn connect(host: &str, port: u16) -> Result<TcpStream> {
        let addr = (host, port);
        let mut last = NsiError::Io("could not resolve RHX address");
        let iter = addr
            .to_socket_addrs()
            .map_err(|_| NsiError::Io("could not resolve RHX address"))?;
        for sa in iter {
            match TcpStream::connect_timeout(&sa, Duration::from_secs(5)) {
                Ok(s) => {
                    s.set_nodelay(true).ok();
                    return Ok(s);
                }
                Err(_) => last = NsiError::Io("could not connect to RHX"),
            }
        }
        Err(last)
    }

    /// Send one RHX text command line (`\n`-terminated).
    fn send_command(stream: &mut TcpStream, cmd: &str) -> Result<()> {
        stream
            .write_all(cmd.as_bytes())
            .map_err(|_| NsiError::Io("failed to write RHX command"))?;
        stream
            .write_all(b"\n")
            .map_err(|_| NsiError::Io("failed to write RHX command"))?;
        stream
            .flush()
            .map_err(|_| NsiError::Io("failed to flush RHX command"))?;
        Ok(())
    }

    /// Issue `get sampleratehertz` and parse the `Return: SampleRateHertz <N>`
    /// reply. Used to confirm the negotiated rate against the board.
    fn query_sample_rate(stream: &mut TcpStream) -> Result<u32> {
        Self::send_command(stream, "get sampleratehertz")?;
        let read_clone = stream
            .try_clone()
            .map_err(|_| NsiError::Io("failed to clone command stream"))?;
        let mut reader = BufReader::new(read_clone);
        let mut line = String::new();
        // One line of reply; RHX answers promptly. A short read timeout guards
        // against a hung peer.
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .map_err(|_| NsiError::Io("failed to set read timeout"))?;
        reader
            .read_line(&mut line)
            .map_err(|_| NsiError::Io("failed to read sample-rate reply"))?;
        let rate = line
            .rsplit(char::is_whitespace)
            .find(|t| !t.is_empty())
            .and_then(|t| t.parse::<u32>().ok())
            .ok_or(NsiError::Io("could not parse sample-rate reply"))?;
        Ok(rate)
    }
}

impl NeuralDevice for IntanRhxDevice {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn open(&mut self, cfg: &StreamConfig) -> Result<()> {
        if self.state == State::Started {
            return Err(NsiError::InvalidState("open while started"));
        }
        if !Version::CORE_V0.is_compatible_with(cfg.version) {
            return Err(NsiError::VersionMismatch {
                required: cfg.version,
                offered: Version::CORE_V0,
            });
        }
        if cfg.dtype != Dtype::I16 {
            return Err(NsiError::ConfigRejected("RHX amplifier dtype is i16"));
        }
        let n = self.config.n_channels() as u32;
        if n == 0 {
            return Err(NsiError::ConfigRejected("no channels enabled"));
        }
        if cfg.n_channels != n {
            return Err(NsiError::ConfigRejected(
                "n_channels must match the configured channel set",
            ));
        }
        let req_rate_milli = (self.config.sample_rate_hz as u64) * 1000;
        if cfg.sample_rate_milli_hz != req_rate_milli {
            return Err(NsiError::ConfigRejected(
                "sample_rate must match the configured RHX rate",
            ));
        }
        if !self
            .capabilities
            .sample_rates_milli_hz
            .contains(&req_rate_milli)
        {
            return Err(NsiError::ConfigRejected("unsupported RHX sample rate"));
        }

        // --- RHX command handshake (see protocol.rs citations) -------------
        let mut cmd = Self::connect(&self.config.host, self.config.command_port)?;

        // 1. Negotiate the sample rate. RHX exposes SampleRateHertz as
        //    read-only on the running controller, so we *confirm* it matches
        //    rather than forcing it (forcing requires a stopped board + rescan).
        let actual = Self::query_sample_rate(&mut cmd)?;
        if actual != self.config.sample_rate_hz {
            return Err(NsiError::ConfigRejected(
                "RHX sample rate does not match requested rate",
            ));
        }

        // 2. Clear any prior TCP data outputs so only our channels stream.
        Self::send_command(&mut cmd, "execute clearalldataoutputs")?;

        // 3. Enable wideband TCP output on each requested amplifier channel.
        //    `set <NATIVE>.tcpdataoutputenabled true`.
        for ch in &self.config.channels {
            Self::send_command(
                &mut cmd,
                &format!("set {ch}.tcpdataoutputenabled true"),
            )?;
        }

        // 4. Point the waveform data socket at our data port and arm it. RHX
        //    binds the listener when Status is set to Connect/Pending; the
        //    driver then connects to it in `start`.
        Self::send_command(
            &mut cmd,
            &format!("set TCPWaveformDataOutput.Port {}", self.config.data_port),
        )?;
        Self::send_command(
            &mut cmd,
            "set TCPWaveformDataOutput.Status Connect",
        )?;

        self.command = Some(cmd);
        self.state = State::Opened;
        Ok(())
    }

    fn start(&mut self, sink: &dyn FrameSink) -> Result<()> {
        if self.state != State::Opened {
            return Err(NsiError::InvalidState("start before open"));
        }

        let n = self.config.n_channels();
        let device_id = self.config.device_id;
        let host = self.config.host.clone();
        let data_port = self.config.data_port;
        let sample_rate_hz = self.config.sample_rate_hz as f64;

        // Connect the binary waveform-data socket.
        let data = Self::connect(&host, data_port)?;
        data.set_read_timeout(Some(Duration::from_secs(5)))
            .map_err(|_| NsiError::Io("failed to set data read timeout"))?;

        // Tell RHX to start running (it begins emitting blocks immediately).
        if let Some(cmd) = self.command.as_mut() {
            Self::send_command(cmd, "set runmode run")?;
        }

        self.running.store(true, Ordering::SeqCst);
        let running = Arc::clone(&self.running);

        // The sink is borrowed for the lifetime of the run. The reader thread
        // needs that borrow; the NeuralDevice contract guarantees the sink
        // outlives the streaming session (caller keeps it alive until stop).
        // `thread::spawn` requires a `'static` body, so we erase the sink's
        // lifetime to `'static` behind a raw pointer and rely on the join in
        // `stop`/`Drop` to end the thread *before* the real borrow can end.
        #[allow(unsafe_code)]
        // SAFETY: `sink: &'a dyn FrameSink` is reborrowed as a raw pointer whose
        // lifetime we extend to `'static`. This is sound because both `stop` and
        // `Drop` join the reader thread before returning, so the thread (and its
        // dereferences of this pointer) cannot outlive the true borrow `'a`.
        let sink_ptr =
            SinkPtr(unsafe { core::mem::transmute::<*const dyn FrameSink, StaticSink>(sink) });

        sink.on_event(&DeviceEvent::Started {
            stream_id: INTAN_STREAM_ID,
        });

        let handle = thread::spawn(move || {
            // `stop`/`Drop` join this thread before returning control, so the
            // borrowed sink stays valid for the whole body. We re-borrow it here.
            let sink: &dyn FrameSink = sink_ptr.get();
            reader_loop(
                data, running, sink, n, device_id, sample_rate_hz,
            );
        });
        self.reader = Some(handle);
        self.state = State::Started;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if self.state != State::Started {
            return Err(NsiError::InvalidState("stop while not started"));
        }
        // Stop RHX first so it stops queueing blocks.
        if let Some(cmd) = self.command.as_mut() {
            // Best-effort: even if the command write fails, we still join the
            // reader so we never leak the thread or dangle the sink borrow.
            let _ = Self::send_command(cmd, "set runmode stop");
        }
        // Halt and join the reader before returning (keeps the sink borrow sound).
        self.running.store(false, Ordering::SeqCst);
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
        self.state = State::Opened;
        Ok(())
    }

    fn stimulate(&mut self, _cmd: &StimulationCommand<'_>) -> Result<StimAck> {
        // RHD controllers are acquisition-only. RHS stim/record support
        // (uploadstimparameters / manualstimtrigger* over the command port,
        // and the TCPDataOutputEnabledStim band) is a planned extension.
        Err(NsiError::Unsupported(
            "Intan RHD is acquisition-only; RHS stimulation is a later extension",
        ))
    }

    fn clock(&self) -> ClockInfo {
        ClockInfo {
            domain_id: INTAN_DOMAIN_ID,
            source: ClockSource::DeviceFree,
            nominal_rate_milli_hz: (self.config.sample_rate_hz as u64) * 1000,
            est_offset_ns: 0,
            est_drift_ppb: 0,
            uncertainty_ns: SYNC_UNCERTAINTY_EXACT,
        }
    }
}

impl Drop for IntanRhxDevice {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
    }
}

/// `*const dyn FrameSink` is not `Send`; this wrapper carries it across the
/// thread boundary. Soundness rests on `stop`/`Drop` joining the reader thread
/// before the borrowed sink can be dropped — see the comment at the spawn site.
/// A `'static`-lifetime-erased `*const dyn FrameSink`. The pointee never truly
/// lives for `'static`; the lifetime is reconstructed by joining the reader
/// thread before the real borrow ends (see the spawn site in `start`).
type StaticSink = *const (dyn FrameSink + 'static);

struct SinkPtr(StaticSink);

impl SinkPtr {
    /// Reborrow the pointee. Sound only on the reader thread, which is joined
    /// before the true borrow ends (see the spawn site).
    #[allow(unsafe_code)]
    #[inline]
    fn get(&self) -> &dyn FrameSink {
        // SAFETY: pointee is `Sync` and outlives the joined reader thread.
        unsafe { &*self.0 }
    }
}

#[allow(unsafe_code)]
// SAFETY: the pointee is `Sync` (FrameSink: Sync) and outlives the thread, which
// is joined before the borrow ends. The pointer is only dereferenced inside the
// reader thread, which holds no other access to it.
unsafe impl Send for SinkPtr {}

/// The reader thread body: pull whole waveform data blocks, decode, and deliver.
fn reader_loop(
    mut data: TcpStream,
    running: Arc<AtomicBool>,
    sink: &dyn FrameSink,
    n_channels: usize,
    device_id: u32,
    sample_rate_hz: f64,
) {
    let block_len = block_bytes(n_channels);
    let mut buf = vec![0u8; block_len];
    // Reusable emit scratch: one header + one interleaved i16 payload per block.
    let mut header = AcquisitionFrameHeader::zeroed();
    header.frame_kind = FrameKind::Acquisition as u8;
    header.dtype = Dtype::I16 as u8;
    header.domain_id = INTAN_DOMAIN_ID;
    header.n_channels = n_channels as u16;
    header.device_id = device_id;
    header.stream_id = INTAN_STREAM_ID;
    header.n_samples = FRAMES_PER_BLOCK as u32;
    header.sync_uncertainty_ns = SYNC_UNCERTAINTY_EXACT;

    let mut payload = vec![0u8; FRAMES_PER_BLOCK * n_channels * 2];
    let mut seq: u64 = 0;
    let start = Instant::now();

    while running.load(Ordering::SeqCst) {
        // Read one whole block. A clean EOF / closed socket ends the run.
        match read_full(&mut data, &mut buf) {
            ReadResult::Full => {}
            ReadResult::Eof => break,
            ReadResult::WouldBlock => {
                // Timed out waiting for data; re-check the running flag and retry.
                continue;
            }
            ReadResult::Err => {
                sink.on_event(&DeviceEvent::Error {
                    detail: "RHX data stream read error",
                });
                break;
            }
        }

        let decoded = match decode_block(&buf, n_channels) {
            Ok(d) => d,
            Err(_) => {
                sink.on_event(&DeviceEvent::Error {
                    detail: "RHX waveform block decode error",
                });
                break;
            }
        };

        // Pack interleaved raw uint16 samples as i16 little-endian (the NSI
        // payload reinterprets the same 2-byte cells; consumers convert to µV
        // via protocol::sample_to_microvolts when they need physical units).
        for (i, s) in decoded.samples.iter().enumerate() {
            let bytes = s.to_le_bytes();
            payload[i * 2] = bytes[0];
            payload[i * 2 + 1] = bytes[1];
        }

        // device_clock_ts = RHX timestamp of frame 0 of this block.
        let ts0 = decoded.timestamps.first().copied().unwrap_or(0) as u64;
        header.seq = seq;
        header.device_clock_ts = ts0;
        header.host_recv_ts_ns = start.elapsed().as_nanos() as u64;
        header.t_mono_ns = if sample_rate_hz > 0.0 {
            (ts0 as f64 * 1.0e9 / sample_rate_hz).round() as u64
        } else {
            0
        };

        // Hot-path delivery: borrowed frame, no allocation.
        let frame = AcquisitionFrame::new_unchecked(&header, &payload);
        sink.on_frame(&frame);
        seq += 1;
    }

    sink.on_event(&DeviceEvent::Stopped {
        stream_id: INTAN_STREAM_ID,
    });
}

enum ReadResult {
    Full,
    Eof,
    WouldBlock,
    Err,
}

/// Read exactly `buf.len()` bytes, distinguishing a clean EOF and a read-timeout
/// (WouldBlock) from a hard error so the caller can re-check its running flag.
fn read_full(stream: &mut TcpStream, buf: &mut [u8]) -> ReadResult {
    let mut filled = 0;
    while filled < buf.len() {
        match stream.read(&mut buf[filled..]) {
            Ok(0) => {
                return if filled == 0 {
                    ReadResult::Eof
                } else {
                    // Partial block then EOF: treat as end-of-stream.
                    ReadResult::Eof
                };
            }
            Ok(k) => filled += k,
            Err(e) => match e.kind() {
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => {
                    if filled == 0 {
                        return ReadResult::WouldBlock;
                    }
                    // Mid-block timeout: keep waiting for the rest of the block.
                    continue;
                }
                std::io::ErrorKind::Interrupted => continue,
                _ => return ReadResult::Err,
            },
        }
    }
    ReadResult::Full
}

// Re-export the µV scaling at the device level for convenience.
pub use protocol::sample_to_microvolts;
