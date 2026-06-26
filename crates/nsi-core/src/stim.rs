//! The symmetric stimulation envelope. **⚠ LOCK** (parametric) / **🔧 OPEN** (arbitrary).
//!
//! [`StimulationCommandHeader`] is a 40-byte `#[repr(C)]` POD header followed by
//! a target list/bitmap and, for `cmd_kind = arbitrary`, a dtype-typed waveform
//! payload. Parametric biphasic is the **core** stim contract; arbitrary-sample
//! waveforms are a negotiated capability (`cap.stim.arbitrary`).

/// Size of the POD stim command header, in bytes. **⚠ LOCK.**
pub const STIM_HEADER_SIZE: usize = 40;

/// Stimulation command kind (the `cmd_kind` byte). **⚠ LOCK.**
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum StimCmdKind {
    /// Parametric biphasic pulse train — the core stim contract.
    ParametricBiphasic = 0,
    /// Arbitrary dtype-typed waveform samples — negotiated capability.
    ArbitrarySamples = 1,
}

impl StimCmdKind {
    /// Decodes a raw `cmd_kind` byte, returning `None` for unknown values.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(StimCmdKind::ParametricBiphasic),
            1 => Some(StimCmdKind::ArbitrarySamples),
            _ => None,
        }
    }
}

/// How [`StimulationCommandHeader::n_targets`] / targets are addressed
/// (the `target_mode` byte). **⚠ LOCK.**
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum TargetMode {
    /// Targets are a channel bitmap.
    ChannelBitmap = 0,
    /// Targets are an explicit channel-index list.
    ChannelList = 1,
    /// All channels are targeted (no target list follows).
    All = 2,
}

impl TargetMode {
    /// Decodes a raw `target_mode` byte, returning `None` for unknown values.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(TargetMode::ChannelBitmap),
            1 => Some(TargetMode::ChannelList),
            2 => Some(TargetMode::All),
            _ => None,
        }
    }
}

/// How [`StimulationCommandHeader::schedule_ts`] is interpreted
/// (the `timing_mode` byte). **⚠ LOCK.**
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum TimingMode {
    /// Execute as soon as possible; `schedule_ts` is ignored.
    Immediate = 0,
    /// Execute at the given raw `device_clock_ts`.
    AtDeviceTs = 1,
    /// Execute at the given common-timebase `t_mono_ns`.
    AtTMonoNs = 2,
}

impl TimingMode {
    /// Decodes a raw `timing_mode` byte, returning `None` for unknown values.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(TimingMode::Immediate),
            1 => Some(TimingMode::AtDeviceTs),
            2 => Some(TimingMode::AtTMonoNs),
            _ => None,
        }
    }
}

/// Sentinel for [`StimulationCommandHeader::n_pulses`] meaning "continuous
/// until an explicit stop".
pub const N_PULSES_CONTINUOUS: u32 = 0;

/// The 40-byte POD stimulation command header. **⚠ LOCK.**
///
/// Field order and offsets are part of the locked wire contract; do not reorder.
/// A target list/bitmap follows immediately, then (for
/// [`StimCmdKind::ArbitrarySamples`]) a dtype-typed waveform payload.
///
/// The parametric fields (`amplitude_uA` .. `n_pulses`) describe a biphasic
/// pulse train and are meaningful for [`StimCmdKind::ParametricBiphasic`].
#[derive(Debug, Clone, Copy)]
#[repr(C)]
#[allow(non_snake_case)] // `amplitude_uA` mirrors the locked wire-spec field name (microamps).
pub struct StimulationCommandHeader {
    /// `cmd_kind` — see [`StimCmdKind`].
    pub cmd_kind: u8,
    /// `target_mode` — see [`TargetMode`].
    pub target_mode: u8,
    /// `timing_mode` — see [`TimingMode`].
    pub timing_mode: u8,
    /// Command flags (reserved for v0; producers set `0`).
    pub flags: u8,
    /// Clock domain for `schedule_ts`.
    pub domain_id: u16,
    /// Number of targets in the following target list/bitmap.
    pub n_targets: u16,
    /// `device_clock_ts` or `t_mono_ns` per `timing_mode`.
    pub schedule_ts: u64,
    /// Parametric: per-phase current, microamps.
    pub amplitude_uA: i32,
    /// Parametric: phase width, microseconds.
    pub phase_us: u32,
    /// Parametric: inter-phase gap, microseconds.
    pub interphase_us: u32,
    /// Parametric: inter-pulse period, microseconds.
    pub period_us: u32,
    /// Parametric: pulse count; `0` = continuous until stop
    /// ([`N_PULSES_CONTINUOUS`]).
    pub n_pulses: u32,
    /// Reserved; must be `0`.
    pub reserved: u32,
}

// ⚠ LOCK: the stim header is exactly 40 bytes.
const _: () = assert!(core::mem::size_of::<StimulationCommandHeader>() == STIM_HEADER_SIZE);

impl StimulationCommandHeader {
    /// Constructs a zeroed header.
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            cmd_kind: 0,
            target_mode: 0,
            timing_mode: 0,
            flags: 0,
            domain_id: 0,
            n_targets: 0,
            schedule_ts: 0,
            amplitude_uA: 0,
            phase_us: 0,
            interphase_us: 0,
            period_us: 0,
            n_pulses: 0,
            reserved: 0,
        }
    }

    /// Decoded [`StimCmdKind`], or `None` if the byte is unknown.
    #[inline]
    #[must_use]
    pub const fn cmd_kind(&self) -> Option<StimCmdKind> {
        StimCmdKind::from_u8(self.cmd_kind)
    }

    /// Decoded [`TargetMode`], or `None` if the byte is unknown.
    #[inline]
    #[must_use]
    pub const fn target_mode(&self) -> Option<TargetMode> {
        TargetMode::from_u8(self.target_mode)
    }

    /// Decoded [`TimingMode`], or `None` if the byte is unknown.
    #[inline]
    #[must_use]
    pub const fn timing_mode(&self) -> Option<TimingMode> {
        TimingMode::from_u8(self.timing_mode)
    }
}

/// A borrowed view of a stimulation command: header + trailing target/payload
/// bytes. Handed to [`stimulate`](crate::device::NeuralDevice::stimulate);
/// borrowed for the duration of the call.
#[derive(Debug, Clone, Copy)]
pub struct StimulationCommand<'a> {
    header: &'a StimulationCommandHeader,
    /// Target list/bitmap immediately following the header, plus any arbitrary
    /// waveform payload. Interpretation depends on `target_mode` / `cmd_kind`.
    trailer: &'a [u8],
}

impl<'a> StimulationCommand<'a> {
    /// Wraps a header and its trailing bytes.
    #[inline]
    #[must_use]
    pub const fn new(header: &'a StimulationCommandHeader, trailer: &'a [u8]) -> Self {
        Self { header, trailer }
    }

    /// The command header.
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &StimulationCommandHeader {
        self.header
    }

    /// The trailing target list/bitmap and optional waveform payload.
    #[inline]
    #[must_use]
    pub const fn trailer(&self) -> &[u8] {
        self.trailer
    }
}

/// Acknowledgement returned by
/// [`stimulate`](crate::device::NeuralDevice::stimulate).
///
/// Reports whether the command was accepted and, when known, the actual
/// scheduled execution time and its uncertainty so closed-loop callers can
/// reconcile intent vs. reality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StimAck {
    /// `true` if the device accepted and scheduled the command.
    pub accepted: bool,
    /// Clock domain of `scheduled_ts`.
    pub domain_id: u16,
    /// Actual scheduled execution time (device or common base per the command's
    /// timing mode); `0` if not applicable / immediate.
    pub scheduled_ts: u64,
    /// ± uncertainty (ns) on `scheduled_ts`;
    /// [`SYNC_UNCERTAINTY_UNKNOWN`](crate::frame::SYNC_UNCERTAINTY_UNKNOWN) if unknown.
    pub uncertainty_ns: u32,
}
