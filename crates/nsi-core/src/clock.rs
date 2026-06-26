//! Clock & synchronization model. **⚠ LOCK** — the crown jewel.
//!
//! Every source lands on a common timebase *with a quantified uncertainty
//! bound*. We never pretend software sync hides on-device delay; we **surface**
//! the bound. [`ClockSource`] is the best→worst hierarchy; [`ClockInfo`] is the
//! per-domain `offset + drift + uncertainty` model the clock service publishes.

/// Available clock disciplines, ordered best → worst. **⚠ LOCK.**
///
/// Discriminants are stable and cross the C ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
#[non_exhaustive]
pub enum ClockSource {
    /// Shared TTL sync / barcode line (Open Ephys-style, < 0.1 ms / 3 days).
    HardwareBarcode = 0,
    /// IEEE-1588 PTP with HW MAC/PHY timestamping (sub-µs).
    Ptp = 1,
    /// LSL-style 4-timestamp host exchange (~150 µs jitter).
    HostNtp = 2,
    /// Free-running device clock, no discipline.
    DeviceFree = 3,
}

impl ClockSource {
    /// Decodes a raw clock-source byte, returning `None` for unknown values.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(ClockSource::HardwareBarcode),
            1 => Some(ClockSource::Ptp),
            2 => Some(ClockSource::HostNtp),
            3 => Some(ClockSource::DeviceFree),
            _ => None,
        }
    }
}

/// Per-domain clock model published by the clock-sync service. **⚠ LOCK.**
///
/// Maps a domain's raw device clock onto the common base via `est_offset_ns`
/// and `est_drift_ppb`, and **surfaces** the residual `uncertainty_ns` rather
/// than hiding it. Software sync cannot see on-device (ADC/USB/driver) delay —
/// only a hardware event line fixes that residual, and we report it honestly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockInfo {
    /// Clock domain this model describes.
    pub domain_id: u16,
    /// The discipline currently in effect for this domain.
    pub source: ClockSource,
    /// Nominal sample/tick rate, in milli-hertz (Hz × 1000).
    pub nominal_rate_milli_hz: u64,
    /// Estimated offset (ns) mapping device clock → common base.
    pub est_offset_ns: i64,
    /// Estimated drift, parts per billion.
    pub est_drift_ppb: i64,
    /// ± uncertainty bound (ns); surfaced, never hidden.
    pub uncertainty_ns: u32,
}

impl ClockInfo {
    /// Maps a raw `device_clock_ts` (in this domain) onto the common timebase
    /// using the current offset/drift model.
    ///
    /// `device_clock_ts` is interpreted relative to the model's reference; the
    /// drift term is applied as `ppb` of the elapsed tick count. Returns the
    /// estimated common-base nanoseconds. The associated uncertainty is
    /// [`ClockInfo::uncertainty_ns`].
    #[must_use]
    pub fn map_to_common(&self, _device_clock_ts: u64) -> u64 {
        // Deferred: the runtime owns the fitted reference epoch and tick→ns
        // conversion. The core only defines the model shape and the signature.
        todo!("clock mapping is implemented by the runtime clock-sync service")
    }
}
