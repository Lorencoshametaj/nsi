//! An emulator [`NeuralDevice`]: a deterministic synthetic acquisition source.
//!
//! This stands in for the (not-yet-present) `nsi-driver-emu` crate. It produces
//! interleaved (sample-major) `i16` frames at a configured geometry, filling a
//! single **pre-allocated** header + payload buffer that it re-fills and
//! re-presents every chunk. Nothing is allocated after [`open`](NeuralDevice::open).
//!
//! ## Driving model
//!
//! The [`NeuralDevice`] trait hands the [`FrameSink`] to `start` by borrow, so a
//! driver cannot move it onto its own thread without a `'static` bound. The
//! harness therefore owns the producer thread and calls
//! [`EmuDevice::run_blocking`] on it (where the sink borrow is valid), while
//! `start`/`stop` flip the run-state flag the loop observes. This keeps the
//! trait contract intact: probe/bind cost is paid in `open`, and the steady
//! state only re-fills the buffer and calls `on_frame`.

use std::sync::atomic::{AtomicBool, Ordering};

use nsi_core::clock::{ClockInfo, ClockSource};
use nsi_core::device::{
    Capabilities, DeviceDescriptor, DeviceEvent, Features, FrameSink, Geometry, NeuralDevice,
    OverflowPolicy, StreamConfig,
};
use nsi_core::error::{NsiError, Result};
use nsi_core::frame::{AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameKind, SYNC_UNCERTAINTY_EXACT};
use nsi_core::stim::{StimAck, StimulationCommand};
use nsi_core::version::Version;

use crate::clock_src::MonoEpoch;
use crate::config::BenchConfig;

/// Internal lifecycle state of the emulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Constructed, not yet opened.
    Closed,
    /// `open` succeeded; ready to `start`.
    Open,
    /// Streaming.
    Running,
}

/// A deterministic synthetic acquisition device.
pub struct EmuDevice {
    descriptor: DeviceDescriptor,
    capabilities: Capabilities,
    cfg: Option<StreamConfig>,
    state: State,
    stream_id: u32,
    /// Pre-allocated frame header (re-stamped per chunk).
    header: AcquisitionFrameHeader,
    /// Pre-allocated payload buffer (re-filled per chunk).
    payload: Vec<u8>,
    /// Run flag observed by [`run_blocking`](EmuDevice::run_blocking).
    running: AtomicBool,
}

impl EmuDevice {
    /// Builds an emulator advertising capabilities that satisfy `bench`.
    #[must_use]
    pub fn new(bench: &BenchConfig) -> Self {
        let device_id = 0x_E300_0001;
        let descriptor = DeviceDescriptor {
            device_id,
            vendor: String::from("nsi"),
            model: String::from("emu-acquire"),
            serial: String::from("EMU-0000-0001"),
            version: Version::CORE_V0,
            geometry: Geometry::default(),
        };
        let capabilities = Capabilities {
            core_version: Version::CORE_V0,
            max_channels: bench.n_channels.max(1024),
            sample_rates_milli_hz: vec![bench.sample_rate_milli_hz],
            dtypes: vec![Dtype::I16, Dtype::I32, Dtype::F32, Dtype::U16, Dtype::I8],
            stim: None,
            clock_sources: vec![ClockSource::HardwareBarcode, ClockSource::DeviceFree],
            features: Features::EMPTY,
            extensions: Vec::new(),
        };
        Self {
            descriptor,
            capabilities,
            cfg: None,
            state: State::Closed,
            stream_id: 0x_0000_0001,
            header: AcquisitionFrameHeader::zeroed(),
            payload: Vec::new(),
            running: AtomicBool::new(false),
        }
    }

    /// Validates `cfg` against [`Capabilities`], returning the negotiated config.
    fn validate(&self, cfg: &StreamConfig) -> Result<()> {
        if !cfg.version.is_compatible_with(self.capabilities.core_version) {
            return Err(NsiError::VersionMismatch {
                required: self.capabilities.core_version,
                offered: cfg.version,
            });
        }
        if cfg.n_channels == 0 || cfg.n_channels > self.capabilities.max_channels {
            return Err(NsiError::ConfigRejected("n_channels out of range"));
        }
        if !self
            .capabilities
            .sample_rates_milli_hz
            .contains(&cfg.sample_rate_milli_hz)
        {
            return Err(NsiError::ConfigRejected("unsupported sample rate"));
        }
        if !self.capabilities.dtypes.contains(&cfg.dtype) {
            return Err(NsiError::ConfigRejected("unsupported dtype"));
        }
        if cfg.planar && !self.capabilities.features.contains(Features::PLANAR_LAYOUT) {
            return Err(NsiError::ConfigRejected("planar layout unsupported"));
        }
        if matches!(cfg.overflow_policy, OverflowPolicy::BackPressure)
            && !self.capabilities.features.contains(Features::BACKPRESSURE)
        {
            return Err(NsiError::ConfigRejected("back-pressure unsupported"));
        }
        if cfg.chunk_samples == 0 {
            return Err(NsiError::ConfigRejected("chunk_samples must be > 0"));
        }
        Ok(())
    }

    /// The byte length of one filled payload buffer.
    #[must_use]
    pub fn payload_len(&self) -> usize {
        self.payload.len()
    }

    /// Re-fills the pre-allocated payload with a cheap deterministic pattern.
    ///
    /// Interleaved/sample-major `[s0c0, s0c1, .., s0cN, s1c0, ..]`. The pattern
    /// is a per-sample ramp so the writer's fold sees varying bytes; it is
    /// computed in place, allocation-free.
    #[inline]
    fn fill_payload(&mut self, seq: u64) {
        // i16 ramp keyed by seq; wraps naturally.
        let base = seq as i16;
        let buf = &mut self.payload;
        let mut v = base;
        let mut i = 0;
        while i + 1 < buf.len() {
            let b = v.to_le_bytes();
            buf[i] = b[0];
            buf[i + 1] = b[1];
            v = v.wrapping_add(1);
            i += 2;
        }
    }

    /// Produces frames into `sink` until `stop` is set (or `max_frames` is
    /// reached, if `Some`), pacing to the configured rate.
    ///
    /// Runs on the **caller's** thread — the harness producer thread — where the
    /// `sink` borrow is valid. Each iteration re-fills the pre-allocated buffer
    /// and calls [`FrameSink::on_frame`] with a borrowed view: no allocation,
    /// no lock, no syscall on this path (pacing is a busy-spin on the monotonic
    /// clock, not a `sleep`).
    ///
    /// Returns the number of frames produced.
    pub fn run_blocking(
        &mut self,
        sink: &dyn FrameSink,
        epoch: &MonoEpoch,
        stop: &AtomicBool,
        max_frames: Option<u64>,
    ) -> u64 {
        if self.state != State::Running {
            return 0;
        }
        let interval_ns = self
            .cfg
            .as_ref()
            .map(|c| {
                let fps = c.sample_rate_milli_hz as f64 / 1000.0 / c.chunk_samples.max(1) as f64;
                if fps > 0.0 {
                    (1e9 / fps) as u64
                } else {
                    0
                }
            })
            .unwrap_or(0);

        let mut seq: u64 = 0;
        let start_ns = epoch.elapsed_ns();
        sink.on_event(&DeviceEvent::Started {
            stream_id: self.stream_id,
        });

        while self.running.load(Ordering::Relaxed) && !stop.load(Ordering::Relaxed) {
            if let Some(max) = max_frames {
                if seq >= max {
                    break;
                }
            }

            // Pace: target emit time for this frame relative to start.
            if interval_ns > 0 {
                let target = start_ns + seq.saturating_mul(interval_ns);
                // Busy-spin to the target — keeps the producer off syscalls and
                // gives a tight, measurable cadence.
                while epoch.elapsed_ns() < target && !stop.load(Ordering::Relaxed) {
                    std::hint::spin_loop();
                }
            }

            self.fill_payload(seq);
            let now = epoch.elapsed_ns();
            self.header.seq = seq;
            self.header.host_recv_ts_ns = now;
            self.header.t_mono_ns = now;

            // Borrowed zero-copy view over the pre-allocated buffers.
            let frame = AcquisitionFrame::new_unchecked(&self.header, &self.payload);
            sink.on_frame(&frame);
            seq += 1;
        }

        sink.on_event(&DeviceEvent::Stopped {
            stream_id: self.stream_id,
        });
        seq
    }
}

impl NeuralDevice for EmuDevice {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn open(&mut self, cfg: &StreamConfig) -> Result<()> {
        if self.state == State::Running {
            return Err(NsiError::InvalidState("cannot open while running"));
        }
        self.validate(cfg)?;

        // Pay the allocation cost here, once — never on the hot path.
        let dtype = cfg.dtype;
        let payload_len = (cfg.n_channels as usize)
            .checked_mul(cfg.chunk_samples as usize)
            .and_then(|n| n.checked_mul(dtype.size()))
            .ok_or(NsiError::ConfigRejected("payload size overflow"))?;
        self.payload = vec![0u8; payload_len];

        // Stamp the immutable header fields for this stream.
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = dtype as u8;
        h.flags = 0;
        h.domain_id = 0;
        h.n_channels = u16::try_from(cfg.n_channels)
            .map_err(|_| NsiError::ConfigRejected("n_channels exceeds u16"))?;
        h.device_id = self.descriptor.device_id;
        h.stream_id = self.stream_id;
        h.n_samples = cfg.chunk_samples;
        h.sync_uncertainty_ns = SYNC_UNCERTAINTY_EXACT;
        self.header = h;

        self.cfg = Some(cfg.clone());
        self.state = State::Open;
        Ok(())
    }

    fn start(&mut self, _sink: &dyn FrameSink) -> Result<()> {
        match self.state {
            State::Closed => Err(NsiError::InvalidState("start before open")),
            State::Running => Err(NsiError::InvalidState("already started")),
            State::Open => {
                self.state = State::Running;
                self.running.store(true, Ordering::Relaxed);
                // The actual production loop is driven by `run_blocking` on the
                // harness producer thread (the trait's borrowed sink cannot be
                // moved onto a driver-owned thread).
                Ok(())
            }
        }
    }

    fn stop(&mut self) -> Result<()> {
        self.running.store(false, Ordering::Relaxed);
        if self.state == State::Running {
            self.state = State::Open;
        }
        Ok(())
    }

    fn stimulate(&mut self, _cmd: &StimulationCommand<'_>) -> Result<StimAck> {
        // Acquisition-only emulator: no stim capability advertised.
        Err(NsiError::Unsupported("emu device is acquisition-only"))
    }

    fn clock(&self) -> ClockInfo {
        ClockInfo {
            domain_id: 0,
            source: ClockSource::DeviceFree,
            nominal_rate_milli_hz: self
                .cfg
                .as_ref()
                .map(|c| c.sample_rate_milli_hz)
                .unwrap_or(0),
            est_offset_ns: 0,
            est_drift_ppb: 0,
            // Same-host synthetic source: exact within the harness epoch.
            uncertainty_ns: SYNC_UNCERTAINTY_EXACT,
        }
    }
}
