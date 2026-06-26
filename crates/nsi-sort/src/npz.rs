//! A hand-rolled, **stored** (uncompressed) `.npz` zip writer matching
//! SpikeInterface's `NpzSortingExtractor` layout.
//!
//! A NumPy `.npz` is just a ZIP archive whose members are individual `.npy`
//! files (one per named array). `np.savez` writes them **stored** (compression
//! method 0), which is exactly what we emit here — no DEFLATE, no external
//! crates. The archive opens with `numpy.load(...)` and, with the array names
//! below, with `spikeinterface.read_npz_sorting(...)`.
//!
//! ## NpzSortingExtractor schema (verified against the SpikeInterface source)
//!
//! `spikeinterface/core/npzsortingextractor.py`, `NpzSortingExtractor.write_sorting`
//! and `__init__` (the relevant lines are quoted in this crate's task notes):
//!
//! - `unit_ids` — 1-D array of the unit ids.
//! - `num_segment` — `np.array([n_segments], dtype="int64")` (note: singular).
//! - `sampling_frequency` — `np.array([fs], dtype="float64")`.
//! - For each segment `seg`:
//!   - `spike_indexes_seg{seg}` — `int64`, **all units' spike sample indices
//!     concatenated and sorted ascending**.
//!   - `spike_labels_seg{seg}` — `int64`, the parallel unit-id for each spike.
//!
//! On read, `NpzSortingSegment` recovers a unit's train as
//! `spike_indexes[spike_labels == unit_id]`, and `write_sorting` builds the
//! arrays by appending `sp_ind` and `[unit_id] * len(sp_ind)` per unit, then
//! `order = np.argsort(spike_indexes)`. We reproduce that exactly (single
//! segment 0) so a round trip through SpikeInterface yields the same trains.
//!
//! Source: <https://github.com/SpikeInterface/spikeinterface> —
//! `src/spikeinterface/core/npzsortingextractor.py`.

use std::io::Write;
use std::path::Path;

use nsi_core::error::{NsiError, Result};

use crate::npy::{npy_f64, npy_i64};
use crate::result::Sorting;

/// One named member of the zip: a file name and its raw (stored) bytes.
struct Member {
    name: String,
    data: Vec<u8>,
}

/// Builds the in-memory byte image of a stored (uncompressed) `.npz` archive for
/// `sorting`, with the `NpzSortingExtractor` array layout (single segment 0).
///
/// Exposed (not just [`write_npz`]) so tests can round-trip without touching the
/// filesystem.
#[must_use]
pub fn npz_bytes(sorting: &Sorting) -> Vec<u8> {
    // unit_ids
    let unit_ids: Vec<i64> = sorting.unit_ids();

    // Single segment: concatenate every unit's (index, label) then sort by index
    // — byte-for-byte the order `np.argsort(spike_indexes)` produces.
    let mut pairs: Vec<(i64, i64)> = Vec::new();
    for u in &sorting.units {
        for &idx in &u.spike_indexes {
            pairs.push((idx as i64, u.id as i64));
        }
    }
    // Stable sort by index keeps a deterministic order for equal indices.
    pairs.sort_by_key(|&(idx, _)| idx);
    let spike_indexes: Vec<i64> = pairs.iter().map(|&(i, _)| i).collect();
    let spike_labels: Vec<i64> = pairs.iter().map(|&(_, l)| l).collect();

    let members = vec![
        Member {
            name: "unit_ids.npy".to_string(),
            data: npy_i64(&unit_ids),
        },
        Member {
            name: "num_segment.npy".to_string(),
            data: npy_i64(&[1]),
        },
        Member {
            name: "sampling_frequency.npy".to_string(),
            data: npy_f64(&[sorting.sampling_frequency]),
        },
        Member {
            name: "spike_indexes_seg0.npy".to_string(),
            data: npy_i64(&spike_indexes),
        },
        Member {
            name: "spike_labels_seg0.npy".to_string(),
            data: npy_i64(&spike_labels),
        },
    ];

    build_stored_zip(&members)
}

/// Writes the `NpzSortingExtractor`-layout `.npz` for `sorting` to `path`.
pub fn write_npz(sorting: &Sorting, path: impl AsRef<Path>) -> Result<()> {
    let bytes = npz_bytes(sorting);
    let mut f = std::fs::File::create(path).map_err(|_| NsiError::Io("create npz"))?;
    f.write_all(&bytes).map_err(|_| NsiError::Io("write npz"))
}

// ---------------------------------------------------------------------------
// Minimal stored-ZIP container (PKZIP APPNOTE, method 0 / no encryption).
// ---------------------------------------------------------------------------

/// Assembles a ZIP archive whose members are all **stored** (method 0).
///
/// Layout: a local file header + data for each member, then the central
/// directory (one record per member), then the end-of-central-directory record.
/// Offsets and sizes are tracked as the buffer grows.
fn build_stored_zip(members: &[Member]) -> Vec<u8> {
    let mut out = Vec::new();
    // (crc, compressed_size==uncompressed_size, local_header_offset)
    let mut central: Vec<(u32, u32, u32)> = Vec::with_capacity(members.len());

    for m in members {
        let offset = out.len() as u32;
        let crc = crc32(&m.data);
        let size = m.data.len() as u32;
        // Local file header (signature 0x04034b50).
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // general purpose flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method 0 = stored
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x21u16.to_le_bytes()); // mod date (1980-01-01)
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes()); // compressed size
        out.extend_from_slice(&size.to_le_bytes()); // uncompressed size
        out.extend_from_slice(&(m.name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        out.extend_from_slice(m.name.as_bytes());
        out.extend_from_slice(&m.data);
        central.push((crc, size, offset));
    }

    let cd_start = out.len() as u32;
    for (m, &(crc, size, offset)) in members.iter().zip(central.iter()) {
        // Central directory file header (signature 0x02014b50).
        out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method 0
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x21u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(m.name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra length
        out.extend_from_slice(&0u16.to_le_bytes()); // comment length
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        out.extend_from_slice(&offset.to_le_bytes()); // local header offset
        out.extend_from_slice(m.name.as_bytes());
    }
    let cd_size = out.len() as u32 - cd_start;

    // End of central directory record (signature 0x06054b50).
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // this disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // disk with CD start
    out.extend_from_slice(&(members.len() as u16).to_le_bytes()); // entries this disk
    out.extend_from_slice(&(members.len() as u16).to_le_bytes()); // total entries
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_start.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment length
    out
}

/// CRC-32 (IEEE 802.3 / zlib polynomial `0xEDB88320`), as ZIP requires.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// A minimal stored-`.npz` reader for round-trip tests: returns the named
/// members as `(name, npy_bytes)`. Only the stored (method 0) layout this crate
/// writes is supported. Reads the local file headers sequentially.
#[cfg(test)]
fn read_stored_zip_members(buf: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos + 4 <= buf.len() {
        let sig = u32::from_le_bytes(buf[pos..pos + 4].try_into().ok()?);
        if sig != 0x0403_4b50 {
            break; // reached the central directory
        }
        let method = u16::from_le_bytes(buf[pos + 8..pos + 10].try_into().ok()?);
        let comp_size = u32::from_le_bytes(buf[pos + 18..pos + 22].try_into().ok()?) as usize;
        let name_len = u16::from_le_bytes(buf[pos + 26..pos + 28].try_into().ok()?) as usize;
        let extra_len = u16::from_le_bytes(buf[pos + 28..pos + 30].try_into().ok()?) as usize;
        let name_start = pos + 30;
        let data_start = name_start + name_len + extra_len;
        let name = std::str::from_utf8(&buf[name_start..name_start + name_len]).ok()?.to_string();
        if method != 0 {
            return None;
        }
        let data = buf[data_start..data_start + comp_size].to_vec();
        out.push((name, data));
        pos = data_start + comp_size;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npy::parse_npy_1d;
    use crate::result::Unit;

    #[test]
    fn crc32_matches_known_vector() {
        // The CRC-32 of b"123456789" is the canonical 0xCBF43926 check value.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    fn read_i64_member(members: &[(String, Vec<u8>)], name: &str) -> Vec<i64> {
        let data = &members.iter().find(|(n, _)| n == name).unwrap().1;
        let (descr, n, payload) = parse_npy_1d(data).unwrap();
        assert_eq!(descr, "<i8");
        let mut v = Vec::new();
        for c in payload[..n * 8].chunks_exact(8) {
            v.push(i64::from_le_bytes(c.try_into().unwrap()));
        }
        v
    }

    #[test]
    fn npz_layout_matches_npzsortingextractor_schema() {
        // Two units with interleaved spike times so we can verify the
        // concatenate-then-argsort ordering NpzSortingExtractor uses.
        let mut s = Sorting::new(30_000.0, 1000);
        let mut u0 = Unit::new(0);
        u0.push(10, 0);
        u0.push(30, 0);
        let mut u1 = Unit::new(1);
        u1.push(20, 0);
        u1.push(40, 0);
        s.units = vec![u0, u1];

        let bytes = npz_bytes(&s);
        let members = read_stored_zip_members(&bytes).unwrap();
        let names: Vec<&str> = members.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"unit_ids.npy"));
        assert!(names.contains(&"num_segment.npy"));
        assert!(names.contains(&"sampling_frequency.npy"));
        assert!(names.contains(&"spike_indexes_seg0.npy"));
        assert!(names.contains(&"spike_labels_seg0.npy"));

        assert_eq!(read_i64_member(&members, "unit_ids.npy"), vec![0, 1]);
        assert_eq!(read_i64_member(&members, "num_segment.npy"), vec![1]);
        // Concatenated [(10,0),(30,0),(20,1),(40,1)] sorted by index:
        // indexes = [10,20,30,40], labels = [0,1,0,1].
        assert_eq!(
            read_i64_member(&members, "spike_indexes_seg0.npy"),
            vec![10, 20, 30, 40]
        );
        assert_eq!(
            read_i64_member(&members, "spike_labels_seg0.npy"),
            vec![0, 1, 0, 1]
        );

        // sampling_frequency is an f64 array [30000.0].
        let sf = &members
            .iter()
            .find(|(n, _)| n == "sampling_frequency.npy")
            .unwrap()
            .1;
        let (descr, n, payload) = parse_npy_1d(sf).unwrap();
        assert_eq!(descr, "<f8");
        assert_eq!(n, 1);
        assert_eq!(f64::from_le_bytes(payload[..8].try_into().unwrap()), 30_000.0);
    }

    #[test]
    fn npz_reconstructs_unit_trains_like_spikeinterface() {
        // Emulate NpzSortingSegment: train(unit) = indexes[labels == unit].
        let mut s = Sorting::new(20_000.0, 500);
        let mut u0 = Unit::new(0);
        u0.push(5, 0);
        u0.push(105, 0);
        let mut u1 = Unit::new(1);
        u1.push(50, 0);
        s.units = vec![u0, u1];

        let bytes = npz_bytes(&s);
        let members = read_stored_zip_members(&bytes).unwrap();
        let idx = read_i64_member(&members, "spike_indexes_seg0.npy");
        let lab = read_i64_member(&members, "spike_labels_seg0.npy");

        let train = |unit: i64| -> Vec<i64> {
            idx.iter()
                .zip(lab.iter())
                .filter(|(_, &l)| l == unit)
                .map(|(&i, _)| i)
                .collect()
        };
        assert_eq!(train(0), vec![5, 105]);
        assert_eq!(train(1), vec![50]);
    }

    #[test]
    fn npz_zip_has_valid_eocd_and_round_trips_to_disk() {
        let mut s = Sorting::new(30_000.0, 100);
        let mut u0 = Unit::new(0);
        u0.push(1, 0);
        s.units = vec![u0];
        let dir = std::env::temp_dir().join(format!("nsi-npz-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("sorting.npz");
        write_npz(&s, &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        // End-of-central-directory signature present near the tail.
        assert!(bytes.windows(4).any(|w| w == 0x0605_4b50u32.to_le_bytes()));
        let members = read_stored_zip_members(&bytes).unwrap();
        assert_eq!(members.len(), 5);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
