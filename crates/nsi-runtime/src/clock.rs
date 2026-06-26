//! The runtime **clock service**: per-domain discipline of raw device clocks
//! onto a common timebase.
//!
//! [`nsi-core`](nsi_core) defines the *shape* of the clock model
//! ([`ClockInfo`](nsi_core::ClockInfo): source + offset + drift + uncertainty)
//! but leaves the fitting and the tick→ns mapping to the runtime — that is what
//! this module owns. The [`ClockService`] holds a [`DomainModel`] per clock
//! domain, ingests `(device_clock_ts, host_recv_ts_ns)` observations, and
//! publishes a [`ClockInfo`] that maps any raw device timestamp onto the common
//! base while **surfacing** the residual uncertainty rather than hiding it.
//!
//! The fitting math (the offset/drift estimator) is stubbed in v0; the data
//! model, the per-domain registry, and the public surface are complete.

use std::collections::HashMap;

use nsi_core::clock::{ClockInfo, ClockSource};

/// The fitted timing model for a single clock domain.
///
/// Maps a raw device tick count onto common-base nanoseconds via a reference
/// epoch plus an offset/drift fit, and tracks the residual uncertainty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DomainModel {
    /// The domain this model describes.
    pub domain_id: u16,
    /// The discipline currently in effect.
    pub source: ClockSource,
    /// Nominal tick rate, milli-hertz (ticks/s × 1000).
    pub nominal_rate_milli_hz: u64,
    /// Reference device tick the fit is anchored at.
    pub ref_device_ts: u64,
    /// Common-base nanoseconds corresponding to `ref_device_ts`.
    pub ref_common_ns: u64,
    /// Estimated offset (ns) at the reference epoch.
    pub est_offset_ns: i64,
    /// Estimated drift, parts per billion.
    pub est_drift_ppb: i64,
    /// Current ± uncertainty bound, nanoseconds.
    pub uncertainty_ns: u32,
}

impl DomainModel {
    /// Creates an undisciplined model for `domain_id` at `nominal_rate_milli_hz`
    /// with the given `source` and maximal (unknown) uncertainty.
    #[must_use]
    pub fn new(domain_id: u16, source: ClockSource, nominal_rate_milli_hz: u64) -> Self {
        Self {
            domain_id,
            source,
            nominal_rate_milli_hz,
            ref_device_ts: 0,
            ref_common_ns: 0,
            est_offset_ns: 0,
            est_drift_ppb: 0,
            uncertainty_ns: nsi_core::frame::SYNC_UNCERTAINTY_UNKNOWN,
        }
    }

    /// Folds one synchronization observation — a raw device tick and the host
    /// monotonic nanoseconds it was received at — into the fit.
    ///
    /// Refines `est_offset_ns`, `est_drift_ppb`, and `uncertainty_ns`.
    pub fn observe(&mut self, _device_clock_ts: u64, _host_recv_ts_ns: u64) {
        // Deferred: a recursive offset/drift estimator (e.g. a clamped
        // least-squares or Kalman update) that also shrinks/grows the
        // uncertainty bound. The model fields and registry are complete.
        todo!("offset/drift estimator update")
    }

    /// Maps a raw `device_clock_ts` in this domain onto common-base
    /// nanoseconds using the current fit.
    #[must_use]
    pub fn map_to_common(&self, _device_clock_ts: u64) -> u64 {
        // Deferred: ref_common_ns + tick→ns(elapsed) + drift correction.
        todo!("apply offset/drift fit to map ticks to common-base ns")
    }

    /// Projects this fitted model into the core-published [`ClockInfo`].
    #[must_use]
    pub fn to_clock_info(&self) -> ClockInfo {
        ClockInfo {
            domain_id: self.domain_id,
            source: self.source,
            nominal_rate_milli_hz: self.nominal_rate_milli_hz,
            est_offset_ns: self.est_offset_ns,
            est_drift_ppb: self.est_drift_ppb,
            uncertainty_ns: self.uncertainty_ns,
        }
    }
}

/// The per-domain clock-synchronization service.
///
/// Registers a [`DomainModel`] per clock domain, ingests observations, and
/// publishes [`ClockInfo`]. There is one logical service per runtime instance.
#[derive(Debug, Default)]
pub struct ClockService {
    domains: HashMap<u16, DomainModel>,
}

impl ClockService {
    /// Creates an empty clock service with no registered domains.
    #[must_use]
    pub fn new() -> Self {
        Self {
            domains: HashMap::new(),
        }
    }

    /// Registers (or replaces) the model for a clock domain.
    pub fn register(&mut self, model: DomainModel) {
        self.domains.insert(model.domain_id, model);
    }

    /// Returns the fitted model for `domain_id`, if registered.
    #[must_use]
    pub fn model(&self, domain_id: u16) -> Option<&DomainModel> {
        self.domains.get(&domain_id)
    }

    /// Feeds one sync observation into a domain's model.
    ///
    /// Returns `false` if `domain_id` is not registered.
    pub fn observe(&mut self, domain_id: u16, device_clock_ts: u64, host_recv_ts_ns: u64) -> bool {
        match self.domains.get_mut(&domain_id) {
            Some(m) => {
                m.observe(device_clock_ts, host_recv_ts_ns);
                true
            }
            None => false,
        }
    }

    /// Publishes the current [`ClockInfo`] for `domain_id`, if registered.
    #[must_use]
    pub fn clock_info(&self, domain_id: u16) -> Option<ClockInfo> {
        self.domains.get(&domain_id).map(DomainModel::to_clock_info)
    }

    /// Maps a raw device timestamp in `domain_id` onto the common timebase,
    /// or `None` if the domain is not registered.
    #[must_use]
    pub fn map_to_common(&self, domain_id: u16, device_clock_ts: u64) -> Option<u64> {
        self.domains
            .get(&domain_id)
            .map(|m| m.map_to_common(device_clock_ts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_and_publish_info() {
        let mut svc = ClockService::new();
        assert!(svc.model(7).is_none());
        svc.register(DomainModel::new(7, ClockSource::Ptp, 30_000_000));

        let info = svc.clock_info(7).unwrap();
        assert_eq!(info.domain_id, 7);
        assert_eq!(info.source, ClockSource::Ptp);
        assert_eq!(info.nominal_rate_milli_hz, 30_000_000);
        assert_eq!(info.uncertainty_ns, nsi_core::frame::SYNC_UNCERTAINTY_UNKNOWN);
    }

    #[test]
    fn observe_unknown_domain_is_false() {
        let mut svc = ClockService::new();
        assert!(!svc.observe(1, 0, 0));
    }
}
