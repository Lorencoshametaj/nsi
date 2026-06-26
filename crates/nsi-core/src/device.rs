//! The driver contract. **⚠ LOCK.**
//!
//! [`NeuralDevice`] is the in-process / reference-driver trait; [`FrameSink`]
//! is the buffer-granular consumer callback. The hot path
//! ([`FrameSink::on_frame`]) is called with **borrowed chunks** on an isolated
//! RT thread and must perform **no allocation, no locks, no syscalls** —
//! verified by the conformance suite against the emulator driver.
//!
//! This module also defines the negotiated metadata: [`DeviceDescriptor`]
//! (identity + electrode/well geometry + channel map), [`Capabilities`]
//! (the queried feature set), and [`StreamConfig`] (the negotiated open).

use crate::clock::{ClockInfo, ClockSource};
use crate::error::Result;
use crate::frame::{AcquisitionFrame, Dtype};
use crate::stim::{StimAck, StimulationCommand};
use crate::version::{ExtId, Version};

/// A buffer-granular acquisition consumer. **⚠ LOCK.**
///
/// `on_frame` is invoked with a **borrowed**, zero-copy [`AcquisitionFrame`] on
/// the RT thread — never per-sample. Implementations **must not** allocate,
/// take locks, or make syscalls on this path; the conformance suite enforces
/// this. `Sync` is required because the RT thread borrows the sink shared.
pub trait FrameSink: Sync {
    /// Consume one borrowed frame. Hot path: no alloc, no locks, no syscalls.
    fn on_frame(&self, frame: &AcquisitionFrame<'_>);

    /// Consume one out-of-band device event (gaps, state changes, errors).
    /// Not on the steady-state sample path; modest work is acceptable here.
    fn on_event(&self, event: &DeviceEvent);
}

/// An NSI device driver. **⚠ LOCK.**
///
/// `open`/`stop` run on a control thread; `start` hands frames to the
/// [`FrameSink`] on an isolated RT thread. Probe/bind never happen on the hot
/// path — all abstraction cost is paid once, during negotiation.
pub trait NeuralDevice: Send {
    /// Static device identity + geometry. Cheap, returns a borrow.
    fn descriptor(&self) -> &DeviceDescriptor;

    /// The negotiated feature set. Query before use; pick a fast path if a
    /// feature is present, a documented fallback if not.
    fn capabilities(&self) -> &Capabilities;

    /// Negotiate and validate `cfg` against [`Capabilities`]. A `(domain,
    /// opset)` mismatch is a hard error
    /// ([`NsiError::VersionMismatch`](crate::error::NsiError::VersionMismatch));
    /// an unsatisfiable config yields
    /// [`NsiError::ConfigRejected`](crate::error::NsiError::ConfigRejected).
    fn open(&mut self, cfg: &StreamConfig) -> Result<()>;

    /// Begin streaming. `sink` receives borrowed chunks on the RT thread. The
    /// driver **must not** allocate after `start`.
    fn start(&mut self, sink: &dyn FrameSink) -> Result<()>;

    /// Stop streaming. Runs on the control thread.
    fn stop(&mut self) -> Result<()>;

    /// Issue a stimulation command. Only meaningful when
    /// [`Capabilities::stim`] is `Some`; otherwise returns
    /// [`NsiError::Unsupported`](crate::error::NsiError::Unsupported).
    fn stimulate(&mut self, cmd: &StimulationCommand<'_>) -> Result<StimAck>;

    /// Current clock model for this device's primary domain.
    fn clock(&self) -> ClockInfo;
}

/// An out-of-band device event delivered via [`FrameSink::on_event`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeviceEvent {
    /// Streaming has started; carries the active stream id.
    Started {
        /// The stream that started.
        stream_id: u32,
    },
    /// Streaming has stopped.
    Stopped {
        /// The stream that stopped.
        stream_id: u32,
    },
    /// A sequence gap was detected; `missed` frames were lost before `seq`.
    SequenceGap {
        /// Sequence number of the first frame received after the gap.
        seq: u64,
        /// Number of frames lost in the gap.
        missed: u64,
    },
    /// A hot-path lane overflowed; data was dropped per the edge policy.
    Overflow {
        /// Number of frames dropped.
        dropped: u64,
    },
    /// The clock discipline for a domain changed (e.g. lost PTP lock).
    ClockChanged {
        /// Affected clock domain.
        domain_id: u16,
        /// The new source in effect.
        source: ClockSource,
    },
    /// A device-level error occurred.
    Error {
        /// Human-readable detail (static; no per-event allocation).
        detail: &'static str,
    },
}

// ---------------------------------------------------------------------------
// Geometry — electrode / well layout (ProbeInterface-style).
// ---------------------------------------------------------------------------

/// 3-D physical position of a contact, in micrometres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position3D {
    /// X coordinate (µm).
    pub x: f32,
    /// Y coordinate (µm).
    pub y: f32,
    /// Z coordinate (µm).
    pub z: f32,
}

/// One physical electrode / contact and its placement.
///
/// `shank` / `well` group contacts on multi-shank probes and multi-well plates.
#[derive(Debug, Clone, PartialEq)]
pub struct Electrode {
    /// Stable contact identifier within the device.
    pub contact_id: u32,
    /// Physical position (µm).
    pub position: Position3D,
    /// Shank index for multi-shank probes (`0` if single-shank).
    pub shank: u16,
    /// Well index for multi-well plates / HD-MEAs (`0` if single-well).
    pub well: u16,
}

/// Device electrode/well geometry and the channel→electrode mapping.
///
/// `channel_map[i]` is the `contact_id` driving acquisition channel `i`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Geometry {
    /// All physical electrodes/contacts on the device.
    pub electrodes: Vec<Electrode>,
    /// Acquisition-channel → `contact_id` map (index = channel).
    pub channel_map: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Descriptor — static identity + geometry + capabilities.
// ---------------------------------------------------------------------------

/// Static, negotiated device identity, geometry, and capability set.
///
/// Self-describing at-rest metadata (NWB-style core types); carries the
/// `(domain, opset)` [`Version`] tag for negotiation.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceDescriptor {
    /// Stable device identifier (matches `device_id` in frame headers).
    pub device_id: u32,
    /// Vendor name, e.g. `"openephys"`.
    pub vendor: String,
    /// Model / product name.
    pub model: String,
    /// Free-form serial / hardware revision string.
    pub serial: String,
    /// Descriptor schema version `(domain, opset)`.
    pub version: Version,
    /// Electrode/well geometry and channel map.
    pub geometry: Geometry,
}

// ---------------------------------------------------------------------------
// Capabilities — the queried feature set (§3).
// ---------------------------------------------------------------------------

/// Stimulation capabilities, present only on stim-capable devices.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(non_snake_case)] // `max_amplitude_uA` mirrors the wire-spec units (microamps).
pub struct StimCaps {
    /// Maximum number of simultaneously addressable stim targets.
    pub max_targets: u32,
    /// Maximum per-phase amplitude, microamps.
    pub max_amplitude_uA: i32,
    /// Whether arbitrary-sample waveforms are supported (`cap.stim_arbitrary`).
    pub arbitrary: bool,
    /// Declared worst-case command → execution latency bound, nanoseconds
    /// (exercised by the conformance stim round-trip test).
    pub latency_bound_ns: u64,
}

/// Negotiable feature flags packed into [`Capabilities::features`].
///
/// A typed bitset over the `u64` feature word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Features(u64);

impl Features {
    /// bit0 — supports the planar / channel-major payload layout.
    pub const PLANAR_LAYOUT: Features = Features(1 << 0);
    /// bit1 — supports hardware barcode/TTL sync line ingest.
    pub const HARDWARE_SYNC: Features = Features(1 << 1);
    /// bit2 — supports back-pressure (vs. drop-with-gap) overflow policy.
    pub const BACKPRESSURE: Features = Features(1 << 2);

    /// An empty feature set.
    pub const EMPTY: Features = Features(0);

    /// Wraps a raw feature word.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        Features(bits)
    }

    /// Returns the raw feature word.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Returns `true` if every feature in `other` is present.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Features) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl core::ops::BitOr for Features {
    type Output = Features;
    #[inline]
    fn bitor(self, rhs: Features) -> Features {
        Features(self.0 | rhs.0)
    }
}

/// The queried device capability set (§3). **⚠ LOCK.**
///
/// Query before use: the host calls
/// [`capabilities`](NeuralDevice::capabilities), picks a fast path if a feature
/// is present, a documented fallback if not — never a silent
/// lowest-common-denominator.
#[derive(Debug, Clone, PartialEq)]
pub struct Capabilities {
    /// Core waist version `(domain, opset)` this device implements.
    pub core_version: Version,
    /// Maximum number of acquisition channels.
    pub max_channels: u32,
    /// Discrete supported sample rates, milli-hertz.
    pub sample_rates_milli_hz: Vec<u64>,
    /// Supported sample dtypes (the conformance baseline is `i16`).
    pub dtypes: Vec<Dtype>,
    /// Stimulation capabilities; `None` for acquisition-only devices.
    pub stim: Option<StimCaps>,
    /// Available clock sources, best → worst.
    pub clock_sources: Vec<ClockSource>,
    /// Bitset of optional negotiable features.
    pub features: Features,
    /// Namespaced vendor extensions.
    pub extensions: Vec<ExtId>,
}

// ---------------------------------------------------------------------------
// StreamConfig — the negotiated open (§4).
// ---------------------------------------------------------------------------

/// Per-edge overflow policy for the hot-path lane.
///
/// The choice is **observable**: a silent revert-to-copy/drop blows the latency
/// budget without an error, so the policy is explicit and reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OverflowPolicy {
    /// Drop the oldest frames and flag the gap on the next delivered frame
    /// (`flags.GAP_BEFORE`). Bounded latency, lossy.
    DropWithGap,
    /// Back-pressure the producer (block until space). Lossless, may stall —
    /// requires [`Features::BACKPRESSURE`].
    BackPressure,
}

/// The negotiated stream configuration passed to
/// [`open`](NeuralDevice::open). **⚠ LOCK.**
///
/// Validated against [`Capabilities`]; carries the `(domain, opset)`
/// [`Version`] tag negotiated with the consumer. `sample_rate` lives here, not
/// in the frame header — it is constant per stream and kept off the hot path.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamConfig {
    /// Negotiated wire version `(domain, opset)`.
    pub version: Version,
    /// Number of channels to stream.
    pub n_channels: u32,
    /// Requested sample rate, milli-hertz (must be in
    /// [`Capabilities::sample_rates_milli_hz`]).
    pub sample_rate_milli_hz: u64,
    /// Requested sample dtype.
    pub dtype: Dtype,
    /// Request the planar / channel-major payload layout (requires
    /// [`Features::PLANAR_LAYOUT`]).
    pub planar: bool,
    /// Preferred clock source (best available is used if `None`).
    pub clock_source: Option<ClockSource>,
    /// Overflow policy for the hot-path lane.
    pub overflow_policy: OverflowPolicy,
    /// Hint: target samples-per-channel per delivered frame (chunk size). The
    /// driver may round to a hardware-natural value.
    pub chunk_samples: u32,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            version: Version::CORE_V0,
            n_channels: 0,
            sample_rate_milli_hz: 0,
            dtype: Dtype::I16,
            planar: false,
            clock_source: None,
            overflow_policy: OverflowPolicy::DropWithGap,
            chunk_samples: 0,
        }
    }
}
