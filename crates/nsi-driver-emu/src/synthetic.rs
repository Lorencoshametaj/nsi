//! The synthetic signal generator: a fully software [`NeuralDevice`].
//!
//! [`SyntheticDevice`] emits valid 64-byte [`AcquisitionFrame`]s with a
//! configurable channel count, sample rate, dtype, and waveform. The `seq`
//! counter is monotonic, `device_clock_ts` advances by `chunk_samples` per
//! frame, and the payload is a deterministic signal — by default realistic
//! extracellular activity (a noisy baseline with sparse biphasic spikes). It is
//! the reference producer used to test the runtime, conformance suite, and
//! benchmarks with zero hardware.
//!
//! ## Allocation discipline
//!
//! All buffers (header + payload scratch) are allocated in [`open`]. The emit
//! path ([`emit_chunk`](SyntheticDevice::emit_chunk), driven by [`start`]) only
//! mutates the pre-allocated buffers and hands out a borrowed
//! [`AcquisitionFrame`] — no heap traffic after `start`, per the [`FrameSink`]
//! contract.
//!
//! [`AcquisitionFrame`]: nsi_core::frame::AcquisitionFrame
//! [`NeuralDevice`]: nsi_core::device::NeuralDevice
//! [`FrameSink`]: nsi_core::device::FrameSink
//! [`open`]: nsi_core::device::NeuralDevice::open
//! [`start`]: nsi_core::device::NeuralDevice::start

use nsi_core::clock::{ClockInfo, ClockSource};
use nsi_core::device::{
    Capabilities, DeviceDescriptor, DeviceEvent, Features, FrameSink, Geometry, NeuralDevice,
    StimCaps, StreamConfig,
};
use nsi_core::error::{NsiError, Result};
use nsi_core::frame::{
    AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameFlags, FrameKind, SYNC_UNCERTAINTY_EXACT,
};
use nsi_core::stim::{StimAck, StimCmdKind, StimulationCommand};
use nsi_core::version::Version;

use crate::codec::{encode_sample, Layout};
#[cfg(test)]
use crate::waveform::Waveform;
use crate::waveform::WaveformParams;

/// Default clock domain owned by an emulator device.
const EMU_DOMAIN_ID: u16 = 0;
/// Default stream id handed out on `open`.
const EMU_STREAM_ID: u32 = 1;

/// Configuration for a [`SyntheticDevice`].
///
/// Identity/geometry are fixed at construction; the streaming parameters
/// (channels, rate, dtype, layout) are negotiated via [`StreamConfig`] at
/// [`open`](NeuralDevice::open). This struct seeds both the descriptor and the
/// advertised [`Capabilities`].
#[derive(Debug, Clone, PartialEq)]
pub struct SyntheticConfig {
    /// Device id reported in the descriptor and every frame header.
    pub device_id: u32,
    /// Maximum channels the emulator will advertise / accept.
    pub max_channels: u32,
    /// Discrete sample rates advertised, milli-hertz.
    pub sample_rates_milli_hz: Vec<u64>,
    /// Dtypes advertised (the conformance baseline `i16` should be present).
    pub dtypes: Vec<Dtype>,
    /// Whether to advertise (and accept) stimulation.
    pub stim_capable: bool,
    /// The signal parameters used to synthesize the payload.
    pub waveform: WaveformParams,
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        Self {
            device_id: 0xE_000_001,
            max_channels: 384,
            sample_rates_milli_hz: vec![30_000_000, 20_000_000, 10_000_000],
            dtypes: vec![Dtype::I16, Dtype::I32, Dtype::F32, Dtype::U16, Dtype::I8],
            stim_capable: true,
            waveform: WaveformParams::default(),
        }
    }
}

/// The lifecycle state of a [`SyntheticDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Constructed; not yet opened.
    Closed,
    /// `open` succeeded; ready to `start`.
    Opened,
    /// Actively streaming.
    Started,
}

/// A software [`NeuralDevice`] that synthesizes acquisition frames.
///
/// Construct with [`SyntheticDevice::new`], then drive it through the standard
/// [`NeuralDevice`] lifecycle (`open` → `start` → … → `stop`). After `start`,
/// call [`emit_chunk`](Self::emit_chunk) to push one frame to the sink (a real
/// runtime would call this from its RT thread on a timer).
pub struct SyntheticDevice {
    config: SyntheticConfig,
    descriptor: DeviceDescriptor,
    capabilities: Capabilities,
    state: State,

    // Negotiated at `open`:
    stream: Option<StreamRuntime>,
}

/// Per-stream runtime state and pre-allocated scratch buffers.
struct StreamRuntime {
    cfg: StreamConfig,
    layout: Layout,
    /// Reusable header (mutated per chunk).
    header: AcquisitionFrameHeader,
    /// Reusable payload scratch, sized to one chunk.
    payload: Vec<u8>,
    /// Monotonic frame counter.
    seq: u64,
    /// Absolute sample index of the next sample to emit (sample 0 of next chunk).
    sample_cursor: u64,
}

impl SyntheticDevice {
    /// Builds a synthetic device from `config`, deriving its descriptor and
    /// advertised capabilities. The device starts in the `Closed` state.
    #[must_use]
    pub fn new(config: SyntheticConfig) -> Self {
        let descriptor = DeviceDescriptor {
            device_id: config.device_id,
            vendor: "nsi".to_string(),
            model: "synthetic-emulator".to_string(),
            serial: "EMU-0000".to_string(),
            version: Version::CORE_V0,
            geometry: Self::default_geometry(config.max_channels),
        };

        let stim = if config.stim_capable {
            Some(StimCaps {
                max_targets: config.max_channels,
                max_amplitude_uA: 1_000,
                arbitrary: true,
                latency_bound_ns: 1_000_000,
            })
        } else {
            None
        };

        let capabilities = Capabilities {
            core_version: Version::CORE_V0,
            max_channels: config.max_channels,
            sample_rates_milli_hz: config.sample_rates_milli_hz.clone(),
            dtypes: config.dtypes.clone(),
            stim,
            clock_sources: vec![ClockSource::HardwareBarcode, ClockSource::DeviceFree],
            features: Features::PLANAR_LAYOUT | Features::HARDWARE_SYNC,
            extensions: Vec::new(),
        };

        Self {
            config,
            descriptor,
            capabilities,
            state: State::Closed,
            stream: None,
        }
    }

    /// Builds a synthetic device with default configuration.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(SyntheticConfig::default())
    }

    /// A trivial linear geometry: `n` contacts at 20 µm pitch, identity channel map.
    fn default_geometry(n: u32) -> Geometry {
        use nsi_core::device::{Electrode, Position3D};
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

    /// Validates `cfg` against the advertised capabilities, returning the error
    /// the spec mandates on rejection.
    fn validate(&self, cfg: &StreamConfig) -> Result<()> {
        if !Version::CORE_V0.is_compatible_with(cfg.version) {
            return Err(NsiError::VersionMismatch {
                required: cfg.version,
                offered: Version::CORE_V0,
            });
        }
        if cfg.n_channels == 0 || cfg.n_channels > self.config.max_channels {
            return Err(NsiError::ConfigRejected("n_channels out of range"));
        }
        if cfg.n_channels > u16::MAX as u32 {
            return Err(NsiError::ConfigRejected(
                "n_channels exceeds frame header field width",
            ));
        }
        if !self
            .config
            .sample_rates_milli_hz
            .contains(&cfg.sample_rate_milli_hz)
        {
            return Err(NsiError::ConfigRejected("unsupported sample rate"));
        }
        if !self.config.dtypes.contains(&cfg.dtype) {
            return Err(NsiError::ConfigRejected("unsupported dtype"));
        }
        if cfg.planar && !self.capabilities.features.contains(Features::PLANAR_LAYOUT) {
            return Err(NsiError::ConfigRejected("planar layout not supported"));
        }
        if cfg.chunk_samples == 0 {
            return Err(NsiError::ConfigRejected("chunk_samples must be non-zero"));
        }
        Ok(())
    }

    /// Fills the pre-allocated payload buffer for the current chunk, advancing
    /// the sample cursor. No allocation; pure compute over the scratch buffer.
    fn fill_payload(rt: &mut StreamRuntime, params: &WaveformParams) {
        let n_channels = rt.cfg.n_channels as usize;
        let n_samples = rt.cfg.chunk_samples as usize;
        let dtype = rt.cfg.dtype;
        let elem = dtype.size();
        let rate_hz = rt.cfg.sample_rate_milli_hz as f64 / 1000.0;

        for s in 0..n_samples {
            let abs_index = rt.sample_cursor + s as u64;
            for c in 0..n_channels {
                let value = params.sample(c as u32, abs_index, rate_hz);
                let bytes = encode_sample(value, dtype);
                let off = rt
                    .layout
                    .byte_offset(c, s, n_channels, n_samples, elem);
                rt.payload[off..off + elem].copy_from_slice(&bytes[..elem]);
            }
        }
        rt.sample_cursor += n_samples as u64;
    }

    /// Synthesizes one chunk and delivers it to `sink` as a borrowed
    /// [`AcquisitionFrame`]. Returns [`NsiError::InvalidState`] unless the device
    /// is `Started`.
    ///
    /// This is the steady-state emit path. A runtime would call it from an
    /// isolated RT thread, paced by the sample rate; here it is explicit so
    /// tests can step the generator deterministically.
    pub fn emit_chunk(&mut self, sink: &dyn FrameSink) -> Result<()> {
        if self.state != State::Started {
            return Err(NsiError::InvalidState("emit_chunk before start"));
        }
        let params = self.config.waveform;
        let rt = self
            .stream
            .as_mut()
            .ok_or(NsiError::InvalidState("no open stream"))?;

        Self::fill_payload(rt, &params);

        // Advance per-frame header fields.
        rt.header.seq = rt.seq;
        rt.header.n_samples = rt.cfg.chunk_samples;
        // device_clock_ts counts samples since stream open (sample 0 of chunk).
        rt.header.device_clock_ts = rt.sample_cursor - rt.cfg.chunk_samples as u64;
        rt.header.t_mono_ns = 0; // not mapped; the clock service owns this.
        rt.seq += 1;

        let frame = AcquisitionFrame::new(&rt.header, &rt.payload)?;
        sink.on_frame(&frame);
        Ok(())
    }
}

impl NeuralDevice for SyntheticDevice {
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
        self.validate(cfg)?;

        let layout = if cfg.planar {
            Layout::Planar
        } else {
            Layout::Interleaved
        };

        let mut header = AcquisitionFrameHeader::zeroed();
        header.frame_kind = FrameKind::Acquisition as u8;
        header.dtype = cfg.dtype as u8;
        header.flags = if cfg.planar {
            FrameFlags::PLANAR.bits()
        } else {
            FrameFlags::EMPTY.bits()
        };
        header.domain_id = EMU_DOMAIN_ID;
        header.n_channels = cfg.n_channels as u16;
        header.device_id = self.config.device_id;
        header.stream_id = EMU_STREAM_ID;
        // Emulator timing is exact within its own synthetic domain.
        header.sync_uncertainty_ns = SYNC_UNCERTAINTY_EXACT;

        let payload_bytes =
            cfg.n_channels as usize * cfg.chunk_samples as usize * cfg.dtype.size();

        self.stream = Some(StreamRuntime {
            cfg: cfg.clone(),
            layout,
            header,
            payload: vec![0u8; payload_bytes],
            seq: 0,
            sample_cursor: 0,
        });
        self.state = State::Opened;
        Ok(())
    }

    fn start(&mut self, sink: &dyn FrameSink) -> Result<()> {
        match self.state {
            State::Closed => return Err(NsiError::InvalidState("start before open")),
            State::Started => return Err(NsiError::InvalidState("start while started")),
            State::Opened => {}
        }
        self.state = State::Started;
        sink.on_event(&DeviceEvent::Started {
            stream_id: EMU_STREAM_ID,
        });
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if self.state != State::Started {
            return Err(NsiError::InvalidState("stop while not started"));
        }
        self.state = State::Opened;
        Ok(())
    }

    fn stimulate(&mut self, cmd: &StimulationCommand<'_>) -> Result<StimAck> {
        let caps = self
            .capabilities
            .stim
            .as_ref()
            .ok_or(NsiError::Unsupported("device is acquisition-only"))?;

        let header = cmd.header();
        match header.cmd_kind() {
            Some(StimCmdKind::ParametricBiphasic) => {}
            Some(StimCmdKind::ArbitrarySamples) if caps.arbitrary => {}
            Some(StimCmdKind::ArbitrarySamples) => {
                return Err(NsiError::Unsupported("arbitrary waveforms not supported"))
            }
            None => return Err(NsiError::InvalidArgument("unknown cmd_kind")),
            // `StimCmdKind` is `#[non_exhaustive]`; reject kinds this emulator
            // does not yet model rather than silently mis-stimulating.
            Some(_) => return Err(NsiError::Unsupported("unrecognized stim cmd_kind")),
        }
        if header.amplitude_uA.unsigned_abs() as i64 > caps.max_amplitude_uA as i64 {
            return Err(NsiError::InvalidArgument("amplitude exceeds max"));
        }

        // The emulator "schedules" immediately and acknowledges exactly.
        Ok(StimAck {
            accepted: true,
            domain_id: header.domain_id,
            scheduled_ts: header.schedule_ts,
            uncertainty_ns: SYNC_UNCERTAINTY_EXACT,
        })
    }

    fn clock(&self) -> ClockInfo {
        let rate = self
            .stream
            .as_ref()
            .map(|s| s.cfg.sample_rate_milli_hz)
            .unwrap_or(0);
        ClockInfo {
            domain_id: EMU_DOMAIN_ID,
            source: ClockSource::DeviceFree,
            nominal_rate_milli_hz: rate,
            est_offset_ns: 0,
            est_drift_ppb: 0,
            uncertainty_ns: SYNC_UNCERTAINTY_EXACT,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    /// A test sink that records a summary of the frames it receives. Uses
    /// atomics (no locks, no unsafe, `Sync`) and copies header fields out —
    /// it never retains the borrowed frame.
    #[derive(Default)]
    struct CountingSink {
        frames: AtomicU64,
        last_seq: AtomicU64,
        last_len: AtomicUsize,
        started: AtomicBool,
    }

    impl FrameSink for CountingSink {
        fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
            self.frames.fetch_add(1, Ordering::Relaxed);
            self.last_seq.store(frame.header().seq, Ordering::Relaxed);
            self.last_len.store(frame.payload().len(), Ordering::Relaxed);
        }
        fn on_event(&self, event: &DeviceEvent) {
            if matches!(event, DeviceEvent::Started { .. }) {
                self.started.store(true, Ordering::Relaxed);
            }
        }
    }

    fn open_cfg(n_channels: u32, chunk: u32, dtype: Dtype, planar: bool) -> StreamConfig {
        StreamConfig {
            version: Version::CORE_V0,
            n_channels,
            sample_rate_milli_hz: 30_000_000,
            dtype,
            planar,
            clock_source: None,
            overflow_policy: nsi_core::device::OverflowPolicy::DropWithGap,
            chunk_samples: chunk,
        }
    }

    #[test]
    fn lifecycle_and_monotonic_seq() {
        let mut dev = SyntheticDevice::with_defaults();
        let sink = CountingSink::default();
        dev.open(&open_cfg(32, 100, Dtype::I16, false)).unwrap();
        dev.start(&sink).unwrap();
        assert!(sink.started.load(Ordering::Relaxed));

        for _ in 0..5 {
            dev.emit_chunk(&sink).unwrap();
        }
        assert_eq!(sink.frames.load(Ordering::Relaxed), 5);
        assert_eq!(sink.last_seq.load(Ordering::Relaxed), 4);
        assert_eq!(sink.last_len.load(Ordering::Relaxed), 32 * 100 * 2);
        dev.stop().unwrap();
    }

    #[test]
    fn emit_before_start_is_invalid_state() {
        let mut dev = SyntheticDevice::with_defaults();
        let sink = CountingSink::default();
        dev.open(&open_cfg(4, 8, Dtype::F32, false)).unwrap();
        assert!(matches!(
            dev.emit_chunk(&sink),
            Err(NsiError::InvalidState(_))
        ));
    }

    #[test]
    fn rejects_bad_config() {
        let mut dev = SyntheticDevice::with_defaults();
        assert!(matches!(
            dev.open(&open_cfg(0, 8, Dtype::I16, false)),
            Err(NsiError::ConfigRejected(_))
        ));
        assert!(matches!(
            dev.open(&open_cfg(8, 0, Dtype::I16, false)),
            Err(NsiError::ConfigRejected(_))
        ));
    }

    #[test]
    fn planar_sets_flag_and_layout() {
        let mut dev = SyntheticDevice::with_defaults();
        let sink = CountingSink::default();
        dev.open(&open_cfg(8, 16, Dtype::I16, true)).unwrap();
        dev.start(&sink).unwrap();
        dev.emit_chunk(&sink).unwrap();
        let rt = dev.stream.as_ref().unwrap();
        assert!(rt.header.flags().is_planar());
        assert_eq!(rt.layout, Layout::Planar);
    }

    #[test]
    fn device_clock_advances_by_chunk() {
        let mut dev = SyntheticDevice::with_defaults();
        let sink = CountingSink::default();
        dev.open(&open_cfg(4, 50, Dtype::I32, false)).unwrap();
        dev.start(&sink).unwrap();
        dev.emit_chunk(&sink).unwrap();
        assert_eq!(dev.stream.as_ref().unwrap().header.device_clock_ts, 0);
        dev.emit_chunk(&sink).unwrap();
        assert_eq!(dev.stream.as_ref().unwrap().header.device_clock_ts, 50);
    }

    /// Decodes an i16 interleaved payload back to normalized full-scale floats,
    /// returning the per-channel sample series (channel-major).
    fn decode_i16_channels(payload: &[u8], n_channels: usize, n_samples: usize) -> Vec<Vec<f64>> {
        let mut out = vec![Vec::with_capacity(n_samples); n_channels];
        for s in 0..n_samples {
            for c in 0..n_channels {
                let off = (s * n_channels + c) * 2;
                let v = i16::from_le_bytes([payload[off], payload[off + 1]]);
                out[c].push(v as f64 / i16::MAX as f64);
            }
        }
        out
    }

    /// Runs the emulator for `n_samples` total and returns per-channel series.
    fn collect_series(
        cfg: SyntheticConfig,
        n_channels: u32,
        chunk: u32,
        rate_milli: u64,
        total_samples: usize,
    ) -> Vec<Vec<f64>> {
        struct Capture {
            n_channels: usize,
            chunk: usize,
            series: std::sync::Mutex<Vec<Vec<f64>>>,
        }
        impl FrameSink for Capture {
            fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
                let decoded = decode_i16_channels(frame.payload(), self.n_channels, self.chunk);
                let mut g = self.series.lock().unwrap();
                for (c, s) in decoded.into_iter().enumerate() {
                    g[c].extend_from_slice(&s);
                }
            }
            fn on_event(&self, _event: &DeviceEvent) {}
        }
        let mut dev = SyntheticDevice::new(cfg);
        let mut scfg = open_cfg(n_channels, chunk, Dtype::I16, false);
        scfg.sample_rate_milli_hz = rate_milli;
        dev.open(&scfg).unwrap();
        let cap = Capture {
            n_channels: n_channels as usize,
            chunk: chunk as usize,
            series: std::sync::Mutex::new(vec![Vec::new(); n_channels as usize]),
        };
        dev.start(&cap).unwrap();
        let n_chunks = total_samples.div_ceil(chunk as usize);
        for _ in 0..n_chunks {
            dev.emit_chunk(&cap).unwrap();
        }
        dev.stop().unwrap();
        cap.series.into_inner().unwrap()
    }

    /// Naive negative-going peak detector over a normalized series: counts local
    /// minima below `-thr`, enforcing a refractory gap in samples.
    fn count_spikes(series: &[f64], thr: f64, refractory: usize) -> (usize, Vec<usize>) {
        let mut idx = Vec::new();
        let mut last = None::<usize>;
        for i in 0..series.len() {
            if series[i] <= -thr {
                // find the minimum within a short window to avoid double counts
                let is_trough = (i == 0 || series[i] <= series[i - 1])
                    && (i + 1 >= series.len() || series[i] <= series[i + 1]);
                if is_trough {
                    match last {
                        Some(l) if i - l < refractory => {}
                        _ => {
                            idx.push(i);
                            last = Some(i);
                        }
                    }
                }
            }
        }
        (idx.len(), idx)
    }

    #[test]
    fn extracellular_is_default() {
        assert_eq!(SyntheticConfig::default().waveform.waveform, Waveform::Extracellular);
    }

    #[test]
    fn baseline_rms_below_spike_amplitude() {
        // With spikes disabled, the baseline noise RMS must be far below the
        // smallest spike trough (0.15 normalized).
        let mut cfg = SyntheticConfig::default();
        cfg.waveform.spike_rate_hz = 0.0; // no spikes → pure baseline
        let rate = 30_000u64;
        let series = collect_series(cfg, 1, 1000, rate * 1000, 30_000);
        let s = &series[0];
        let mean: f64 = s.iter().sum::<f64>() / s.len() as f64;
        let var: f64 = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / s.len() as f64;
        let rms = var.sqrt();
        assert!(rms < 0.05, "baseline RMS {rms} too high");
        assert!(rms < 0.15, "baseline RMS {rms} not below smallest spike trough");
    }

    #[test]
    fn measured_spike_rate_near_configured() {
        // Aggregate the measured spike rate across channels; it should land near
        // the configured mean within tolerance.
        let mut cfg = SyntheticConfig::default();
        cfg.waveform.spike_rate_hz = 8.0;
        let rate = 30_000u64;
        let n_channels = 8u32;
        let seconds = 20usize;
        let total = rate as usize * seconds;
        let series = collect_series(cfg.clone(), n_channels, 3000, rate * 1000, total);

        // Detect with a generous threshold (half the smallest trough, 0.15/2)
        // and a ~1 ms refractory (30 samples at 30 kHz).
        let refractory = 30usize;
        let mut total_spikes = 0usize;
        for ch in &series {
            let (n, idx) = count_spikes(ch, 0.075, refractory);
            total_spikes += n;
            // Refractory respected: no two detections within the window.
            for w in idx.windows(2) {
                assert!(w[1] - w[0] >= refractory, "refractory violated: {} {}", w[0], w[1]);
            }
        }
        let measured = total_spikes as f64 / (n_channels as f64 * seconds as f64);
        assert!(
            (measured - 8.0).abs() < 3.0,
            "measured rate {measured} Hz not near configured 8 Hz"
        );
    }

    #[test]
    fn spikes_are_deterministic_given_seed() {
        let cfg = SyntheticConfig::default();
        let a = collect_series(cfg.clone(), 4, 500, 30_000_000, 5000);
        let b = collect_series(cfg, 4, 500, 30_000_000, 5000);
        assert_eq!(a, b, "same seed must produce identical signal");
    }

    #[test]
    fn stim_roundtrip_and_unsupported() {
        use nsi_core::stim::StimulationCommandHeader;
        let mut dev = SyntheticDevice::with_defaults();
        let mut h = StimulationCommandHeader::zeroed();
        h.cmd_kind = StimCmdKind::ParametricBiphasic as u8;
        h.amplitude_uA = 100;
        let cmd = StimulationCommand::new(&h, &[]);
        let ack = dev.stimulate(&cmd).unwrap();
        assert!(ack.accepted);

        let mut cfg = SyntheticConfig::default();
        cfg.stim_capable = false;
        let mut dev2 = SyntheticDevice::new(cfg);
        assert!(matches!(
            dev2.stimulate(&cmd),
            Err(NsiError::Unsupported(_))
        ));
    }
}
