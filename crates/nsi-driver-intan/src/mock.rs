//! A byte-exact mock Intan RHX TCP server, for hardware-free testing.
//!
//! RHX itself exposes two TCP endpoints: a **text command** port (default 5000)
//! that parses `get`/`set`/`execute` lines, and a **binary waveform-data** port
//! (the `TCPWaveformDataSocket`, default 5001) that streams the waveform data
//! blocks decoded by [`crate::protocol`]. This mock plays the RHX side of both:
//! it answers the minimal command handshake the [`IntanRhxDevice`](crate::IntanRhxDevice)
//! driver performs, and then streams synthetic waveform blocks in the **exact**
//! documented byte format (same magic `0x2ef07a08`, 128 frames/block,
//! `uint32` timestamp + `uint16`-per-channel samples, little-endian, `0.195 µV`
//! scaling).
//!
//! Because the mock encodes with [`crate::protocol::encode_block`] and the driver
//! decodes the wire bytes independently, a test that asserts decoded == encoded
//! is a genuine round-trip through the real RHX wire format — the only thing the
//! real board adds is the analog front-end.
//!
//! The mock binds both listeners on caller-chosen addresses (use port `0` for an
//! OS-assigned ephemeral port; read back the bound ports with
//! [`MockRhxServer::command_addr`] / [`MockRhxServer::data_addr`]).

use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use nsi_core::error::{NsiError, Result};

use crate::protocol::{encode_block, FRAMES_PER_BLOCK};

/// A function that produces the raw `uint16` amplifier sample for a given
/// `(absolute_frame_index, channel)`. The mock turns this into byte-exact
/// blocks. Tests pass a deterministic generator so they can assert fidelity.
pub type SampleFn = Arc<dyn Fn(u64, usize) -> u16 + Send + Sync>;

/// Configuration for a [`MockRhxServer`].
#[derive(Clone)]
pub struct MockConfig {
    /// Number of enabled amplifier channels streamed per frame.
    pub n_channels: usize,
    /// Total waveform data blocks to stream before the data connection closes.
    /// `0` streams until the server is stopped.
    pub blocks: u64,
    /// Sample rate advertised in the command handshake, hertz.
    pub sample_rate_hz: u32,
    /// Per-`(frame, channel)` raw-sample generator.
    pub sample_fn: SampleFn,
}

impl MockConfig {
    /// A default config: `n_channels` channels, `blocks` blocks at 30 kHz, with
    /// a deterministic ramp sample value `frame * 7 + channel` (mod 2^16) so
    /// tests can assert exact decoded values.
    #[must_use]
    pub fn ramp(n_channels: usize, blocks: u64) -> Self {
        Self {
            n_channels,
            blocks,
            sample_rate_hz: 30_000,
            sample_fn: Arc::new(|frame, ch| ((frame.wrapping_mul(7) + ch as u64) % 65536) as u16),
        }
    }
}

/// A running mock RHX server. Drop or [`stop`](Self::stop) to shut it down.
pub struct MockRhxServer {
    command_addr: SocketAddr,
    data_addr: SocketAddr,
    running: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl MockRhxServer {
    /// Binds the command + data listeners at `command_addr` / `data_addr` (use
    /// `127.0.0.1:0` for ephemeral ports) and starts accepting connections.
    pub fn start(command_addr: &str, data_addr: &str, config: MockConfig) -> Result<Self> {
        let cmd_listener =
            TcpListener::bind(command_addr).map_err(|_| NsiError::Io("mock: bind command port"))?;
        let data_listener =
            TcpListener::bind(data_addr).map_err(|_| NsiError::Io("mock: bind data port"))?;
        let command_addr = cmd_listener
            .local_addr()
            .map_err(|_| NsiError::Io("mock: command local_addr"))?;
        let data_addr = data_listener
            .local_addr()
            .map_err(|_| NsiError::Io("mock: data local_addr"))?;

        let running = Arc::new(AtomicBool::new(true));

        // Command-handshake thread: accept one client, answer get/set/execute
        // lines until it disconnects or the server stops.
        let cmd_running = Arc::clone(&running);
        let cmd_cfg = config.clone();
        let cmd_handle = thread::spawn(move || {
            serve_command(cmd_listener, cmd_running, cmd_cfg);
        });

        // Data thread: accept one client, stream waveform blocks.
        let data_running = Arc::clone(&running);
        let data_cfg = config;
        let data_handle = thread::spawn(move || {
            serve_data(data_listener, data_running, data_cfg);
        });

        Ok(Self {
            command_addr,
            data_addr,
            running,
            handles: vec![cmd_handle, data_handle],
        })
    }

    /// The bound command-port address (the port is concrete even if `0` was
    /// requested).
    #[must_use]
    pub fn command_addr(&self) -> SocketAddr {
        self.command_addr
    }

    /// The bound waveform-data-port address.
    #[must_use]
    pub fn data_addr(&self) -> SocketAddr {
        self.data_addr
    }

    /// Signal both server threads to stop and join them.
    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        // Nudge the accept loops out of `accept()` by self-connecting.
        let _ = TcpStream::connect(self.command_addr);
        let _ = TcpStream::connect(self.data_addr);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for MockRhxServer {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            self.stop();
        }
    }
}

/// Serve the text command port: parse the handshake the driver issues and answer
/// like RHX does (`Return: ...` for `get`s, silent acceptance for `set`/`execute`).
fn serve_command(listener: TcpListener, running: Arc<AtomicBool>, cfg: MockConfig) {
    listener.set_nonblocking(false).ok();
    for stream in listener.incoming() {
        if !running.load(Ordering::SeqCst) {
            break;
        }
        let stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        handle_command_client(stream, &running, &cfg);
        if !running.load(Ordering::SeqCst) {
            break;
        }
    }
}

fn handle_command_client(stream: TcpStream, running: &Arc<AtomicBool>, cfg: &MockConfig) {
    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        if !running.load(Ordering::SeqCst) {
            return;
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => return, // client closed
            Ok(_) => {}
            Err(_) => return,
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        let mut tokens = lower.split_whitespace();
        let verb = tokens.next().unwrap_or("");
        match verb {
            // RHX `get` returns "Return: <Param> <Value>". The driver queries the
            // sample rate; everything else gets a generic acknowledgement.
            "get" => {
                let param = tokens.next().unwrap_or("");
                let reply = if param == "sampleratehertz" {
                    format!("Return: SampleRateHertz {}\n", cfg.sample_rate_hz)
                } else {
                    format!("Return: {param} 0\n")
                };
                let _ = writer.write_all(reply.as_bytes());
            }
            // RHX `set`/`execute` mutate state and (on success) emit no data on
            // the command socket; mirror that. A real server would error on bad
            // params, but the driver only sends valid ones.
            "set" | "execute" => {
                let _ = writer.write_all(b"");
            }
            _ => {
                let _ = writer.write_all(b"Error: Unrecognized command\n");
            }
        }
        let _ = writer.flush();
    }
}

/// Serve the binary waveform-data port: accept the driver's connection, then
/// stream `cfg.blocks` byte-exact waveform data blocks.
fn serve_data(listener: TcpListener, running: Arc<AtomicBool>, cfg: MockConfig) {
    for stream in listener.incoming() {
        if !running.load(Ordering::SeqCst) {
            break;
        }
        let mut stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        stream_blocks(&mut stream, &running, &cfg);
        if !running.load(Ordering::SeqCst) {
            break;
        }
        // One streaming session per server lifetime is enough for tests.
        break;
    }
}

fn stream_blocks(stream: &mut TcpStream, running: &Arc<AtomicBool>, cfg: &MockConfig) {
    let n = cfg.n_channels;
    let mut block_idx: u64 = 0;
    let mut frame_base: u64 = 0;
    let mut timestamps = vec![0u32; FRAMES_PER_BLOCK];
    let mut samples = vec![0u16; FRAMES_PER_BLOCK * n];

    loop {
        if !running.load(Ordering::SeqCst) {
            return;
        }
        if cfg.blocks != 0 && block_idx >= cfg.blocks {
            return;
        }
        for f in 0..FRAMES_PER_BLOCK {
            let abs_frame = frame_base + f as u64;
            // RHX timestamps are samples since run start, incrementing by 1.
            timestamps[f] = abs_frame as u32;
            let row = f * n;
            for c in 0..n {
                samples[row + c] = (cfg.sample_fn)(abs_frame, c);
            }
        }
        let bytes = match encode_block(&timestamps, &samples, n) {
            Ok(b) => b,
            Err(_) => return,
        };
        if stream.write_all(&bytes).is_err() {
            return;
        }
        let _ = stream.flush();
        block_idx += 1;
        frame_base += FRAMES_PER_BLOCK as u64;
    }
}

/// Test helper: open a command client, exercise the handshake, and read back the
/// `get sampleratehertz` reply. Exposed so integration tests can sanity-check the
/// mock independently of the driver.
#[doc(hidden)]
pub fn probe_command(addr: SocketAddr) -> Result<u32> {
    let mut stream =
        TcpStream::connect(addr).map_err(|_| NsiError::Io("probe: connect command"))?;
    stream
        .write_all(b"get sampleratehertz\n")
        .map_err(|_| NsiError::Io("probe: write"))?;
    let mut reader = BufReader::new(&mut stream);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|_| NsiError::Io("probe: read"))?;
    let rate = line
        .rsplit(char::is_whitespace)
        .find(|t| !t.is_empty())
        .and_then(|t| t.parse::<u32>().ok())
        .ok_or(NsiError::Io("probe: parse rate"))?;
    Ok(rate)
}
