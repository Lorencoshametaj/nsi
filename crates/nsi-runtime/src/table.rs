//! The **device table**: probe drivers and bind [`NeuralDevice`]s.
//!
//! A [`Probe`] enumerates the devices a driver can offer (returning their
//! [`DeviceDescriptor`]s) and binds one by id into a live, owned
//! [`NeuralDevice`]. The [`DeviceTable`] aggregates probes, caches the
//! discovered descriptors, and hands out bound devices. None of this touches
//! the hot path — all abstraction cost is paid here, once, during negotiation.
//!
//! [`NeuralDevice`]: nsi_core::NeuralDevice
//! [`DeviceDescriptor`]: nsi_core::DeviceDescriptor

use std::boxed::Box;
use std::vec::Vec;

use nsi_core::device::{DeviceDescriptor, NeuralDevice};
use nsi_core::error::{NsiError, Result};

/// A driver-side device source.
///
/// Implementors enumerate the devices they can offer and bind one by
/// `device_id` into an owned [`NeuralDevice`]. Probes run on the control
/// thread only.
pub trait Probe: Send {
    /// A short, stable name for this probe/driver (e.g. `"emu"`), for
    /// diagnostics and disambiguation.
    fn name(&self) -> &str;

    /// Enumerates the devices this probe can currently offer.
    fn enumerate(&self) -> Result<Vec<DeviceDescriptor>>;

    /// Binds the device with `device_id` into a live, owned driver instance.
    ///
    /// Returns [`NsiError::InvalidArgument`] if no such device is offered.
    fn bind(&self, device_id: u32) -> Result<Box<dyn NeuralDevice>>;
}

/// A cached entry: which probe offered a descriptor, and the descriptor itself.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceEntry {
    /// Index of the offering probe within the [`DeviceTable`].
    pub probe_index: usize,
    /// The discovered device descriptor.
    pub descriptor: DeviceDescriptor,
}

/// Aggregates registered [`Probe`]s, caches discovered descriptors, and binds
/// devices by id.
#[derive(Default)]
pub struct DeviceTable {
    probes: Vec<Box<dyn Probe>>,
    /// Cache of the most recent [`DeviceTable::refresh`] enumeration.
    cache: Vec<DeviceEntry>,
}

impl DeviceTable {
    /// Creates an empty device table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            probes: Vec::new(),
            cache: Vec::new(),
        }
    }

    /// Registers a probe, returning its index in the table.
    pub fn register_probe(&mut self, probe: Box<dyn Probe>) -> usize {
        let idx = self.probes.len();
        self.probes.push(probe);
        idx
    }

    /// Number of registered probes.
    #[inline]
    #[must_use]
    pub fn probe_count(&self) -> usize {
        self.probes.len()
    }

    /// Re-enumerates every registered probe and rebuilds the descriptor cache,
    /// returning a borrow of the refreshed cache.
    ///
    /// Propagates the first probe enumeration error.
    pub fn refresh(&mut self) -> Result<&[DeviceEntry]> {
        let mut cache = Vec::new();
        for (probe_index, probe) in self.probes.iter().enumerate() {
            for descriptor in probe.enumerate()? {
                cache.push(DeviceEntry {
                    probe_index,
                    descriptor,
                });
            }
        }
        self.cache = cache;
        Ok(&self.cache)
    }

    /// The most recently cached discovery results (empty until
    /// [`DeviceTable::refresh`] is called).
    #[inline]
    #[must_use]
    pub fn devices(&self) -> &[DeviceEntry] {
        &self.cache
    }

    /// Looks up a cached entry by `device_id`.
    #[must_use]
    pub fn find(&self, device_id: u32) -> Option<&DeviceEntry> {
        self.cache
            .iter()
            .find(|e| e.descriptor.device_id == device_id)
    }

    /// Binds the cached device with `device_id` via the probe that offered it.
    ///
    /// Returns [`NsiError::InvalidArgument`] if the id is not in the cache (call
    /// [`DeviceTable::refresh`] first).
    pub fn bind(&self, device_id: u32) -> Result<Box<dyn NeuralDevice>> {
        let entry = self
            .find(device_id)
            .ok_or(NsiError::InvalidArgument("unknown device_id; refresh first"))?;
        self.probes[entry.probe_index].bind(device_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_core::device::Geometry;
    use nsi_core::version::Version;

    fn descriptor(id: u32) -> DeviceDescriptor {
        DeviceDescriptor {
            device_id: id,
            vendor: "test".into(),
            model: "m".into(),
            serial: "s".into(),
            version: Version::CORE_V0,
            geometry: Geometry::default(),
        }
    }

    struct FakeProbe {
        ids: Vec<u32>,
    }

    impl Probe for FakeProbe {
        fn name(&self) -> &str {
            "fake"
        }
        fn enumerate(&self) -> Result<Vec<DeviceDescriptor>> {
            Ok(self.ids.iter().map(|&id| descriptor(id)).collect())
        }
        fn bind(&self, _device_id: u32) -> Result<Box<dyn NeuralDevice>> {
            // No device impl in this crate; binding is exercised in driver crates.
            Err(NsiError::Unsupported("fake probe cannot bind"))
        }
    }

    #[test]
    fn refresh_caches_descriptors_across_probes() {
        let mut table = DeviceTable::new();
        table.register_probe(Box::new(FakeProbe { ids: vec![1, 2] }));
        table.register_probe(Box::new(FakeProbe { ids: vec![3] }));
        assert_eq!(table.probe_count(), 2);

        let entries = table.refresh().unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(table.find(3).unwrap().probe_index, 1);
        assert!(table.find(99).is_none());
    }

    #[test]
    fn bind_unknown_is_invalid_argument() {
        let table = DeviceTable::new();
        assert!(matches!(
            table.bind(1),
            Err(NsiError::InvalidArgument(_))
        ));
    }
}
