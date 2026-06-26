//! Test harness: an allocation-free recording sink and a reference device.
//!
//! [`RecordingSink`] is a [`nsi_core::FrameSink`] that captures the scalar
//! header fields of every delivered frame into a **pre-allocated, lock-free**
//! ring so its `on_frame` is itself allocation-free and can sit under the
//! [`crate::alloc_guard`] microscope without polluting the measurement.
//!
//! [`MockDevice`] is a minimal, self-contained reference [`nsi_core::NeuralDevice`]
//! used by this crate's own integration tests until `nsi-driver-emu` lands. It
//! is deliberately *honest by construction* so the suite has a known-good
//! baseline; the negative cases are produced by the dedicated misbehaving
//! fixtures ([`GapInjector`], [`LiarDevice`]).

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicUsize, Ordering};

use nsi_core::{
    AcquisitionFrame, AcquisitionFrameHeader, Capabilities, ClockInfo, ClockSource, DeviceDescriptor,
    DeviceEvent, Dtype, Features, FrameSink, Geometry, NeuralDevice, Result,
    StimAck, StimCaps, StimulationCommand, StreamConfig, Version,
};

/// The fixed scalar projection of an [`AcquisitionFrameHeader`] captured per
/// delivered frame. Copying only `Copy` scalars keeps recording alloc-free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRecord {
    /// `frame_kind` byte.
    pub frame_kind: u8,
    /// `dtype` byte.
    pub dtype: u8,
    /// `flags` byte.
    pub flags: u8,
    /// `domain_id`.
    pub domain_id: u16,
    /// `n_channels`.
    pub n_channels: u16,
    /// `seq`.
    pub seq: u64,
    /// `n_samples`.
    pub n_samples: u32,
    /// `sync_uncertainty_ns`.
    pub sync_uncertainty_ns: u32,
    /// `device_clock_ts`.
    pub device_clock_ts: u64,
    /// `t_mono_ns`.
    pub t_mono_ns: u64,
    /// Observed payload byte length (for capability cross-checks).
    pub payload_len: usize,
}

impl FrameRecord {
    fn from_view(frame: &AcquisitionFrame<'_>) -> Self {
        let h = frame.header();
        Self {
            frame_kind: h.frame_kind,
            dtype: h.dtype,
            flags: h.flags,
            domain_id: h.domain_id,
            n_channels: h.n_channels,
            seq: h.seq,
            n_samples: h.n_samples,
            sync_uncertainty_ns: h.sync_uncertainty_ns,
            device_clock_ts: h.device_clock_ts,
            t_mono_ns: h.t_mono_ns,
            payload_len: frame.payload().len(),
        }
    }
}

/// An allocation-free, single-producer recording [`FrameSink`].
///
/// Backed by a fixed-capacity buffer allocated **once** at construction. The
/// RT producer is the only writer of `on_frame`; it bumps a relaxed atomic
/// cursor and writes into a pre-allocated slot, so steady-state recording does
/// not allocate, lock, or syscall. Events are also captured into a pre-sized
/// buffer.
///
/// Reads (e.g. [`RecordingSink::frames`]) must happen after the producer is
/// quiesced (post-`stop`), which is the normal conformance flow.
pub struct RecordingSink {
    frames: Box<[UnsafeCell<FrameRecord>]>,
    events: Box<[UnsafeCell<Option<DeviceEvent>>]>,
    frame_cursor: AtomicUsize,
    event_cursor: AtomicUsize,
    /// Count of `on_frame` calls that arrived after the buffer was full
    /// (recorder capacity exceeded — a test-rig error, not a device fault).
    overrun: AtomicUsize,
}

// SAFETY: `RecordingSink` is `Sync` because the single RT producer is the only
// writer and the conformance flow reads only after the producer is quiesced
// (post-`stop`), so there is never concurrent aliasing of a written slot. The
// atomics order the cursor monotonically; each slot is written at most once
// before being read. Callers MUST honour the "drive to completion, then read"
// contract documented above.
unsafe impl Sync for RecordingSink {}

const ZEROED_RECORD: FrameRecord = FrameRecord {
    frame_kind: 0,
    dtype: 0,
    flags: 0,
    domain_id: 0,
    n_channels: 0,
    seq: 0,
    n_samples: 0,
    sync_uncertainty_ns: 0,
    device_clock_ts: 0,
    t_mono_ns: 0,
    payload_len: 0,
};

impl RecordingSink {
    /// Allocates a recorder sized for up to `frame_capacity` frames and
    /// `event_capacity` events. All allocation happens here, never in `on_frame`.
    #[must_use]
    pub fn with_capacity(frame_capacity: usize, event_capacity: usize) -> Self {
        let frames = (0..frame_capacity)
            .map(|_| UnsafeCell::new(ZEROED_RECORD))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let events = (0..event_capacity)
            .map(|_| UnsafeCell::new(None))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            frames,
            events,
            frame_cursor: AtomicUsize::new(0),
            event_cursor: AtomicUsize::new(0),
            overrun: AtomicUsize::new(0),
        }
    }

    /// Number of frames recorded so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.frame_cursor.load(Ordering::Acquire).min(self.frames.len())
    }

    /// `true` if no frames have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of `on_frame` calls dropped because the recorder buffer was full.
    #[must_use]
    pub fn overrun(&self) -> usize {
        self.overrun.load(Ordering::Acquire)
    }

    /// Snapshot of the recorded frames in arrival order.
    ///
    /// MUST be called after the producer is quiesced (post-`stop`).
    #[must_use]
    pub fn frames(&self) -> Vec<FrameRecord> {
        let n = self.len();
        (0..n)
            // SAFETY: slots `0..n` were each written exactly once by the (now
            // quiesced) producer; no writer is active, so shared reads are sound.
            .map(|i| unsafe { *self.frames[i].get() })
            .collect()
    }

    /// Snapshot of the recorded events in arrival order.
    #[must_use]
    pub fn events(&self) -> Vec<DeviceEvent> {
        let n = self
            .event_cursor
            .load(Ordering::Acquire)
            .min(self.events.len());
        (0..n)
            // SAFETY: same single-writer-then-read discipline as `frames`.
            .filter_map(|i| unsafe { (*self.events[i].get()).clone() })
            .collect()
    }
}

impl FrameSink for RecordingSink {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        // Hot path: no alloc, no lock, no syscall. A relaxed-ish single-writer
        // bump into a pre-allocated slot.
        let idx = self.frame_cursor.fetch_add(1, Ordering::AcqRel);
        if idx < self.frames.len() {
            let rec = FrameRecord::from_view(frame);
            // SAFETY: `idx` is unique to this call (atomic fetch_add) and in
            // bounds; this is the sole writer of slot `idx`, written once.
            unsafe {
                *self.frames[idx].get() = rec;
            }
        } else {
            self.overrun.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn on_event(&self, event: &DeviceEvent) {
        let idx = self.event_cursor.fetch_add(1, Ordering::AcqRel);
        if idx < self.events.len() {
            // SAFETY: unique in-bounds `idx`, sole writer, written once. Cloning
            // a `DeviceEvent` whose payloads are scalars + `&'static str` does
            // not allocate.
            unsafe {
                *self.events[idx].get() = Some(event.clone());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Reference device fixtures.
// ---------------------------------------------------------------------------

/// A scripted, byte-backed frame the [`MockDevice`] will deliver.
///
/// Owns its payload so the device can hand out borrowed [`AcquisitionFrame`]
/// views without allocating during `start`.
#[derive(Debug, Clone)]
pub struct ScriptedFrame {
    /// The header to deliver (its `seq`/timestamps define monotonicity).
    pub header: AcquisitionFrameHeader,
    /// The exact payload bytes (length must equal `header.payload_len()`).
    pub payload: Vec<u8>,
}

/// A minimal, *honest* reference [`NeuralDevice`].
///
/// Plays back a script of [`ScriptedFrame`]s on `start`, emitting
/// [`DeviceEvent::Started`]/`Stopped` and a `SequenceGap` event whenever the
/// script's `seq` jumps. Used as the known-good baseline for the suite.
pub struct MockDevice {
    descriptor: DeviceDescriptor,
    capabilities: Capabilities,
    clock: ClockInfo,
    script: Vec<ScriptedFrame>,
    opened: bool,
    started: bool,
    stream_id: u32,
    /// If set, `stimulate` returns this ack; otherwise stim is unsupported.
    stim_ack: Option<StimAck>,
}

impl MockDevice {
    /// Builds an acquisition-only mock with a default i16 capability set and the
    /// given playback script.
    #[must_use]
    pub fn new(script: Vec<ScriptedFrame>) -> Self {
        let descriptor = DeviceDescriptor {
            device_id: 1,
            vendor: String::from("nsi"),
            model: String::from("mock"),
            serial: String::from("ref-0"),
            version: Version::CORE_V0,
            geometry: Geometry::default(),
        };
        let capabilities = Capabilities {
            core_version: Version::CORE_V0,
            max_channels: 1024,
            sample_rates_milli_hz: vec![30_000_000],
            dtypes: vec![Dtype::I16],
            stim: None,
            clock_sources: vec![ClockSource::HardwareBarcode, ClockSource::DeviceFree],
            features: Features::EMPTY,
            extensions: Vec::new(),
        };
        let clock = ClockInfo {
            domain_id: 0,
            source: ClockSource::HardwareBarcode,
            nominal_rate_milli_hz: 30_000_000,
            est_offset_ns: 0,
            est_drift_ppb: 0,
            uncertainty_ns: 0,
        };
        Self {
            descriptor,
            capabilities,
            clock,
            script,
            opened: false,
            started: false,
            stream_id: 0,
            stim_ack: None,
        }
    }

    /// Enables stimulation support, advertising the given caps and returning
    /// `ack` from [`NeuralDevice::stimulate`].
    #[must_use]
    pub fn with_stim(mut self, caps: StimCaps, ack: StimAck) -> Self {
        self.capabilities.stim = Some(caps);
        self.stim_ack = Some(ack);
        self
    }

    /// Mutable access to the advertised capabilities (for building liar
    /// fixtures that contradict what they later emit).
    pub fn capabilities_mut(&mut self) -> &mut Capabilities {
        &mut self.capabilities
    }
}

impl NeuralDevice for MockDevice {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn open(&mut self, cfg: &StreamConfig) -> Result<()> {
        if !cfg.version.is_compatible_with(self.capabilities.core_version) {
            return Err(nsi_core::NsiError::VersionMismatch {
                required: self.capabilities.core_version,
                offered: cfg.version,
            });
        }
        self.opened = true;
        self.stream_id = 0xABCD;
        Ok(())
    }

    fn start(&mut self, sink: &dyn FrameSink) -> Result<()> {
        if !self.opened {
            return Err(nsi_core::NsiError::InvalidState("start before open"));
        }
        self.started = true;
        sink.on_event(&DeviceEvent::Started {
            stream_id: self.stream_id,
        });

        let mut expected: Option<u64> = None;
        for sf in &self.script {
            if let Some(prev) = expected {
                if sf.header.seq > prev {
                    let missed = sf.header.seq - prev;
                    if missed > 0 {
                        sink.on_event(&DeviceEvent::SequenceGap {
                            seq: sf.header.seq,
                            missed,
                        });
                    }
                }
            }
            expected = Some(sf.header.seq + 1);

            // Borrowed, validated, zero-copy view — the hot path.
            match AcquisitionFrame::new(&sf.header, &sf.payload) {
                Ok(view) => sink.on_frame(&view),
                Err(_) => sink.on_event(&DeviceEvent::Error {
                    detail: "scripted frame failed self-validation",
                }),
            }
        }

        sink.on_event(&DeviceEvent::Stopped {
            stream_id: self.stream_id,
        });
        self.started = false;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.started = false;
        Ok(())
    }

    fn stimulate(&mut self, _cmd: &StimulationCommand<'_>) -> Result<StimAck> {
        match self.stim_ack {
            Some(ack) => Ok(ack),
            None => Err(nsi_core::NsiError::Unsupported("device is acquisition-only")),
        }
    }

    fn clock(&self) -> ClockInfo {
        self.clock
    }
}

/// Builds a contiguous run of honest i16 acquisition frames on domain 0.
///
/// `n_channels`/`n_samples` define the payload size; `seq` starts at `start_seq`
/// and increases by 1; `device_clock_ts` advances by `n_samples` per frame.
#[must_use]
pub fn honest_i16_script(
    start_seq: u64,
    n_frames: u64,
    n_channels: u16,
    n_samples: u32,
) -> Vec<ScriptedFrame> {
    let payload_len = n_channels as usize * n_samples as usize * Dtype::I16.size();
    (0..n_frames)
        .map(|i| {
            let seq = start_seq + i;
            let mut header = AcquisitionFrameHeader::zeroed();
            header.frame_kind = nsi_core::FrameKind::Acquisition as u8;
            header.dtype = Dtype::I16 as u8;
            header.flags = nsi_core::FrameFlags::EMPTY.bits();
            header.domain_id = 0;
            header.n_channels = n_channels;
            header.n_samples = n_samples;
            header.seq = seq;
            header.sync_uncertainty_ns = nsi_core::frame::SYNC_UNCERTAINTY_EXACT;
            header.device_clock_ts = i * n_samples as u64;
            header.t_mono_ns = i * n_samples as u64;
            ScriptedFrame {
                header,
                payload: vec![0u8; payload_len],
            }
        })
        .collect()
}
