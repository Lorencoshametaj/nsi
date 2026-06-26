//! The [`Sorting`] result type: discovered units and their spike trains.
//!
//! A [`Sorting`] is the offline product of the sorter: a set of [`Unit`]s, each
//! with a spike train of **absolute** sample indices (since stream start) and
//! the matching common-timebase timestamps. It carries enough metadata
//! (`sampling_frequency`) to write a SpikeInterface-readable
//! [`NpzSortingExtractor`](crate::npz) `.npz`, and it can also serialise a
//! self-describing JSON sidecar via [`Sorting::write_json`] so the result is
//! never lost even if a downstream reader rejects the npz.

use std::io::Write;
use std::path::Path;

use nsi_core::error::{NsiError, Result};
use nsi_store::json::{object, Json};

/// One discovered unit and its spike train.
#[derive(Debug, Clone, PartialEq)]
pub struct Unit {
    /// Dense 0-based unit id (also the SpikeInterface `unit_id`).
    pub id: u32,
    /// Absolute sample indices (since stream start) of this unit's spikes,
    /// strictly increasing.
    pub spike_indexes: Vec<u64>,
    /// Common-timebase nanosecond timestamps of the spikes (parallel to
    /// `spike_indexes`); `0` entries mean the source chunk was unmapped.
    pub spike_t_mono_ns: Vec<u64>,
}

impl Unit {
    /// A new empty unit with id `id`.
    #[must_use]
    pub fn new(id: u32) -> Self {
        Self {
            id,
            spike_indexes: Vec::new(),
            spike_t_mono_ns: Vec::new(),
        }
    }

    /// Number of spikes in this unit's train.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.spike_indexes.len()
    }

    /// Whether this unit has no spikes.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spike_indexes.is_empty()
    }

    /// Appends a spike (keeps the two parallel vectors in step).
    pub fn push(&mut self, sample_index: u64, t_mono_ns: u64) {
        self.spike_indexes.push(sample_index);
        self.spike_t_mono_ns.push(t_mono_ns);
    }
}

/// The result of a sort: discovered units with their spike trains.
#[derive(Debug, Clone, PartialEq)]
pub struct Sorting {
    /// Sampling frequency in hertz (for `NpzSortingExtractor`).
    pub sampling_frequency: f64,
    /// Total samples-per-channel in the sorted recording (informational).
    pub n_samples: u64,
    /// The discovered units, in ascending id order.
    pub units: Vec<Unit>,
}

impl Sorting {
    /// A new empty sorting at `sampling_frequency`.
    #[must_use]
    pub fn new(sampling_frequency: f64, n_samples: u64) -> Self {
        Self {
            sampling_frequency,
            n_samples,
            units: Vec::new(),
        }
    }

    /// Number of discovered units.
    #[inline]
    #[must_use]
    pub fn n_units(&self) -> usize {
        self.units.len()
    }

    /// Total number of sorted spikes across all units.
    #[must_use]
    pub fn total_spikes(&self) -> u64 {
        self.units.iter().map(|u| u.len() as u64).sum()
    }

    /// The unit ids, in order (the SpikeInterface `unit_ids` array).
    #[must_use]
    pub fn unit_ids(&self) -> Vec<i64> {
        self.units.iter().map(|u| u.id as i64).collect()
    }

    /// Drops units with no spikes and renumbers the survivors densely from `0`,
    /// preserving ascending id order. Returns `self` for chaining.
    pub fn compact(mut self) -> Self {
        self.units.retain(|u| !u.is_empty());
        for (i, u) in self.units.iter_mut().enumerate() {
            u.id = i as u32;
        }
        self
    }

    /// Serialises a self-describing JSON sidecar to `path`.
    ///
    /// The shape is `{ "format": "nsi-sorting-v1", "sampling_frequency": f,
    /// "n_samples": n, "unit_ids": [...], "units": [{ "id": u,
    /// "spike_indexes": [...], "spike_t_mono_ns": [...] }, ...] }`. This is a
    /// loss-free record of the sort independent of the npz.
    pub fn write_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let json = self.to_json();
        let mut f = std::fs::File::create(path).map_err(|_| NsiError::Io("create sorting json"))?;
        f.write_all(json.to_string().as_bytes())
            .map_err(|_| NsiError::Io("write sorting json"))
    }

    /// Builds the JSON value for the sidecar (also useful for round-trip tests).
    #[must_use]
    pub fn to_json(&self) -> Json {
        let units: Vec<Json> = self
            .units
            .iter()
            .map(|u| {
                object([
                    ("id", Json::Int(u.id as i64)),
                    (
                        "spike_indexes",
                        Json::Array(u.spike_indexes.iter().map(|&i| Json::Int(i as i64)).collect()),
                    ),
                    (
                        "spike_t_mono_ns",
                        Json::Array(
                            u.spike_t_mono_ns.iter().map(|&t| Json::Int(t as i64)).collect(),
                        ),
                    ),
                ])
            })
            .collect();
        object([
            ("format", Json::Str("nsi-sorting-v1".to_string())),
            ("sampling_frequency", Json::Float(self.sampling_frequency)),
            ("n_samples", Json::Int(self.n_samples as i64)),
            ("unit_ids", Json::Array(self.unit_ids().into_iter().map(Json::Int).collect())),
            ("units", Json::Array(units)),
        ])
    }

    /// Parses a JSON sidecar previously written by [`write_json`](Self::write_json).
    /// Returns `None` if the document is malformed or has the wrong shape.
    #[must_use]
    pub fn from_json(json: &Json) -> Option<Sorting> {
        let sampling_frequency = json.get("sampling_frequency")?.as_f64()?;
        let n_samples = json.get("n_samples")?.as_i64()? as u64;
        let mut units = Vec::new();
        for u in json.get("units")?.as_array()? {
            let id = u.get("id")?.as_i64()? as u32;
            let idx = u.get("spike_indexes")?.as_array()?;
            let ts = u.get("spike_t_mono_ns")?.as_array()?;
            let mut unit = Unit::new(id);
            for (i, t) in idx.iter().zip(ts.iter()) {
                unit.push(i.as_i64()? as u64, t.as_i64()? as u64);
            }
            units.push(unit);
        }
        Some(Sorting {
            sampling_frequency,
            n_samples,
            units,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_drops_empty_and_renumbers() {
        let mut s = Sorting::new(30_000.0, 1000);
        let mut u0 = Unit::new(0);
        u0.push(10, 0);
        let u1 = Unit::new(1); // empty
        let mut u2 = Unit::new(2);
        u2.push(20, 0);
        s.units = vec![u0, u1, u2];
        let s = s.compact();
        assert_eq!(s.n_units(), 2);
        assert_eq!(s.unit_ids(), vec![0, 1]);
        assert_eq!(s.total_spikes(), 2);
    }

    #[test]
    fn json_round_trips() {
        let mut s = Sorting::new(25_000.0, 500);
        let mut u0 = Unit::new(0);
        u0.push(5, 100);
        u0.push(50, 1000);
        let mut u1 = Unit::new(1);
        u1.push(7, 200);
        s.units = vec![u0, u1];
        let j = s.to_json();
        let back = Sorting::from_json(&j).unwrap();
        assert_eq!(back, s);
    }
}
