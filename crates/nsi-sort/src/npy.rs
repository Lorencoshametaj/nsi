//! A hand-rolled NumPy `.npy` (format v1.0) serialiser for 1-D arrays.
//!
//! The `.npy` format is documented by NumPy as: a 6-byte magic
//! `\x93NUMPY`, a `(major, minor)` version byte pair (`1`, `0`), a little-endian
//! `u16` header length, then an ASCII Python-dict header describing the array
//! (`descr`, `fortran_order`, `shape`), padded with spaces so that the **total**
//! header (magic + version + len field + dict) is a multiple of 64 bytes and
//! ends in `\n`. The raw array bytes follow immediately.
//!
//! We only need the three 1-D dtypes the [`NpzSortingExtractor`](crate::npz)
//! schema uses: little-endian `int64` (`<i8`) and `float64` (`<f8`). Each
//! serialiser returns a complete `.npy` byte buffer ready to be stored in the
//! `.npz` zip.
//!
//! Reference: NumPy "format" module / NEP — the `.npy` v1.0 specification.

/// Magic prefix shared by every `.npy` file.
const MAGIC: &[u8; 6] = b"\x93NUMPY";
/// Header (magic + version + len field + dict) is padded to a multiple of this.
const ALIGN: usize = 64;

/// Builds a complete `.npy` v1.0 byte buffer for a 1-D array.
///
/// `descr` is a NumPy dtype string (e.g. `"<i8"`, `"<f8"`); `n` is the element
/// count; `raw` is the already-encoded little-endian element bytes
/// (`raw.len() == n * element_size`).
fn npy_1d(descr: &str, n: usize, raw: &[u8]) -> Vec<u8> {
    // The dict header. NumPy emits keys in this exact order; readers parse it as
    // a Python literal so order is not significant, but we mirror NumPy's.
    let dict = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({n},), }}"
    );
    // Total prefix before the dict: magic(6) + version(2) + headerlen(2) = 10.
    const PREFIX: usize = MAGIC.len() + 2 + 2;
    // Pad the dict with spaces so (PREFIX + dict_len) % ALIGN == 0, with a
    // trailing '\n' inside the padded region.
    let unpadded = PREFIX + dict.len() + 1; // +1 for the trailing '\n'
    let pad = (ALIGN - (unpadded % ALIGN)) % ALIGN;
    let header_len = dict.len() + pad + 1; // dict + spaces + '\n'
    debug_assert_eq!((PREFIX + header_len) % ALIGN, 0);
    debug_assert!(header_len <= u16::MAX as usize);

    let mut out = Vec::with_capacity(PREFIX + header_len + raw.len());
    out.extend_from_slice(MAGIC);
    out.push(1); // major version
    out.push(0); // minor version
    out.extend_from_slice(&(header_len as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.extend(std::iter::repeat(b' ').take(pad));
    out.push(b'\n');
    out.extend_from_slice(raw);
    out
}

/// Serialises a 1-D little-endian `int64` array (`<i8`) to a `.npy` buffer.
#[must_use]
pub fn npy_i64(values: &[i64]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(values.len() * 8);
    for v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    npy_1d("<i8", values.len(), &raw)
}

/// Serialises a 1-D little-endian `float64` array (`<f8`) to a `.npy` buffer.
#[must_use]
pub fn npy_f64(values: &[f64]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(values.len() * 8);
    for v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    npy_1d("<f8", values.len(), &raw)
}

/// A minimal `.npy` reader used by the round-trip tests: returns
/// `(descr, shape0, payload)` for a 1-D array, or `None` if the buffer is not a
/// well-formed v1.0 `.npy`.
#[must_use]
pub fn parse_npy_1d(buf: &[u8]) -> Option<(String, usize, &[u8])> {
    if buf.len() < 10 || &buf[0..6] != MAGIC {
        return None;
    }
    if buf[6] != 1 {
        return None; // only v1.0 handled here
    }
    let header_len = u16::from_le_bytes([buf[8], buf[9]]) as usize;
    let header_end = 10 + header_len;
    if buf.len() < header_end {
        return None;
    }
    let header = std::str::from_utf8(&buf[10..header_end]).ok()?;
    let descr = extract_field(header, "'descr':")?;
    let shape0 = extract_shape0(header)?;
    Some((descr, shape0, &buf[header_end..]))
}

/// Extracts the quoted string value following `key` in a NumPy header dict.
fn extract_field(header: &str, key: &str) -> Option<String> {
    let after = &header[header.find(key)? + key.len()..];
    let q1 = after.find('\'')?;
    let rest = &after[q1 + 1..];
    let q2 = rest.find('\'')?;
    Some(rest[..q2].to_string())
}

/// Extracts the first shape dimension from a `'shape': (N,)` header.
fn extract_shape0(header: &str) -> Option<usize> {
    let after = &header[header.find("'shape':")? + "'shape':".len()..];
    let open = after.find('(')?;
    let rest = &after[open + 1..];
    let end = rest.find([',', ')'])?;
    rest[..end].trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i64_npy_header_is_aligned_and_round_trips() {
        let vals = vec![1i64, -2, 3, 4, 5];
        let buf = npy_i64(&vals);
        // Header (everything up to and including the payload start) is 64-aligned.
        let header_len = u16::from_le_bytes([buf[8], buf[9]]) as usize;
        assert_eq!((10 + header_len) % 64, 0);
        assert_eq!(buf[6], 1);
        assert_eq!(buf[7], 0);
        let last_header_byte = buf[10 + header_len - 1];
        assert_eq!(last_header_byte, b'\n');

        let (descr, n, payload) = parse_npy_1d(&buf).unwrap();
        assert_eq!(descr, "<i8");
        assert_eq!(n, 5);
        let mut got = Vec::new();
        for c in payload.chunks_exact(8) {
            got.push(i64::from_le_bytes(c.try_into().unwrap()));
        }
        assert_eq!(got, vals);
    }

    #[test]
    fn f64_npy_round_trips() {
        let vals = vec![30_000.0f64];
        let buf = npy_f64(&vals);
        let (descr, n, payload) = parse_npy_1d(&buf).unwrap();
        assert_eq!(descr, "<f8");
        assert_eq!(n, 1);
        let got = f64::from_le_bytes(payload[..8].try_into().unwrap());
        assert_eq!(got, 30_000.0);
    }

    #[test]
    fn empty_array_is_valid() {
        let buf = npy_i64(&[]);
        let (descr, n, payload) = parse_npy_1d(&buf).unwrap();
        assert_eq!(descr, "<i8");
        assert_eq!(n, 0);
        assert!(payload.is_empty());
    }
}
