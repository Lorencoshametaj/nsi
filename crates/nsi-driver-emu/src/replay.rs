//! File / DANDI replay driver — **stub**.
//!
//! [`ReplayDevice`] streams pre-recorded acquisition frames from a file (e.g. a
//! DANDI/NWB export or a raw NSI capture) back through the [`NeuralDevice`]
//! contract, so the rest of the stack can be driven by real recordings without
//! hardware. The module structure, configuration, and trait surface are
//! complete and compile; the decode/IO bodies are deferred (`todo!()`) until a
//! concrete on-disk format is wired up.
//!
//! [`NeuralDevice`]: nsi_core::device::NeuralDevice

use std::path::PathBuf;

use nsi_core::clock::{ClockInfo, ClockSource};
use nsi_core::device::{
    Capabilities, DeviceDescriptor, FrameSink, NeuralDevice, StreamConfig,
};
use nsi_core::error::{NsiError, Result};
use nsi_core::stim::{StimAck, StimulationCommand};

/// Where replay frames are read from.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReplaySource {
    /// A raw NSI capture: concatenated 64-byte headers + payloads.
    NsiRaw(PathBuf),
    /// A DANDI/NWB file; the electrical series path is decoded to frames.
    Dandi {
        /// Path to the `.nwb` file.
        path: PathBuf,
        /// Object path of the `ElectricalSeries` within the file.
        series: String,
    },
}

/// Configuration for a [`ReplayDevice`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayConfig {
    /// The recording to replay.
    pub source: ReplaySource,
    /// Replay speed multiplier (`1.0` = real time); `0.0` = as fast as possible.
    /// Stored as milli-units to keep the config `Eq`.
    pub speed_milli: u64,
    /// Whether to loop back to the start at end-of-file.
    pub loop_playback: bool,
}

impl ReplayConfig {
    /// A real-time, non-looping replay of `source`.
    #[must_use]
    pub fn new(source: ReplaySource) -> Self {
        Self {
            source,
            speed_milli: 1_000,
            loop_playback: false,
        }
    }
}

/// Lifecycle state of a [`ReplayDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
// `Closed` is the initial state the deferred `new` constructor will assign once
// metadata parsing lands; it is part of the documented lifecycle, not dead.
#[allow(dead_code)]
enum State {
    Closed,
    Opened,
    Started,
}

/// A file/DANDI replay [`NeuralDevice`]. **Stub** — IO/decode bodies deferred.
pub struct ReplayDevice {
    // Retained for the deferred decode/seek bodies (`open`/`emit_next`); read
    // once the IO layer lands.
    #[allow(dead_code)]
    config: ReplayConfig,
    descriptor: DeviceDescriptor,
    capabilities: Capabilities,
    state: State,
    stream: Option<StreamConfig>,
}

impl ReplayDevice {
    /// Opens (metadata only) the recording named by `config` and builds a
    /// device whose descriptor/capabilities reflect the recording.
    ///
    /// Deferred: parsing the container header to populate the descriptor and
    /// capabilities from the recording's geometry and sample rate.
    pub fn new(config: ReplayConfig) -> Result<Self> {
        let _ = config;
        todo!("read recording metadata and build descriptor/capabilities")
    }

    /// Decodes and delivers the next frame from the recording to `sink`.
    ///
    /// Returns `Ok(false)` at end-of-file (unless [`ReplayConfig::loop_playback`]
    /// is set, in which case it rewinds and returns `Ok(true)`).
    ///
    /// Deferred: the container decode + zero-copy frame construction.
    pub fn emit_next(&mut self, sink: &dyn FrameSink) -> Result<bool> {
        let _ = sink;
        if self.state != State::Started {
            return Err(NsiError::InvalidState("emit_next before start"));
        }
        todo!("decode next recorded frame and deliver it to the sink")
    }
}

impl NeuralDevice for ReplayDevice {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn open(&mut self, cfg: &StreamConfig) -> Result<()> {
        // A replay device's stream parameters are dictated by the recording;
        // `open` validates that the requested config is consistent with it.
        let _ = cfg;
        todo!("validate requested config against recording and seek to start")
    }

    fn start(&mut self, sink: &dyn FrameSink) -> Result<()> {
        let _ = sink;
        match self.state {
            State::Closed => Err(NsiError::InvalidState("start before open")),
            State::Started => Err(NsiError::InvalidState("start while started")),
            State::Opened => {
                self.state = State::Started;
                Ok(())
            }
        }
    }

    fn stop(&mut self) -> Result<()> {
        if self.state != State::Started {
            return Err(NsiError::InvalidState("stop while not started"));
        }
        self.state = State::Opened;
        Ok(())
    }

    fn stimulate(&mut self, _cmd: &StimulationCommand<'_>) -> Result<StimAck> {
        // A recording cannot be stimulated.
        Err(NsiError::Unsupported("replay device cannot stimulate"))
    }

    fn clock(&self) -> ClockInfo {
        ClockInfo {
            domain_id: 0,
            source: ClockSource::DeviceFree,
            nominal_rate_milli_hz: self
                .stream
                .as_ref()
                .map(|s| s.sample_rate_milli_hz)
                .unwrap_or(0),
            est_offset_ns: 0,
            est_drift_ppb: 0,
            uncertainty_ns: nsi_core::frame::SYNC_UNCERTAINTY_UNKNOWN,
        }
    }
}
