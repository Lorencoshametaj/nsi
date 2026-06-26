//! Raw interleaved `int16` reader for the SpikeGLX / Neuropixels format.
//!
//! SpikeGLX writes acquisition as a **headerless, interleaved, little-endian
//! `int16` `.bin`** file alongside a sidecar **`.meta`** text file of
//! `key=value` lines. This is the most common real raw electrophysiology
//! container, and many public datasets (and any DANDI/NWB recording exported via
//! SpikeInterface `recording.save(format="binary")`) are in exactly this shape.
//!
//! On-disk layout (matching the rest of `nsi-store`'s `int16` convention):
//!
//! ```text
//! <stem>.bin    headerless interleaved LE int16: [s0c0, s0c1, ..., s0cN, s1c0, ...]
//! <stem>.meta   plain text key=value lines (SpikeGLX sidecar)
//! ```
//!
//! Sample `s`, channel `c` lives at byte offset `(s * n_channels + c) * 2`, and
//! the total samples-per-channel is `file_len / (n_channels * 2)`.
//!
//! ## Geometry resolution
//!
//! The channel count and sample rate come from one of three sources, in order:
//!
//! 1. an explicit caller-supplied [`RawGeometry`] (CLI `--channels`/`--rate`),
//! 2. a SpikeGLX `.meta` sidecar with the same stem (keys `nSavedChans` and
//!    `imSampRate`/`niSampRate`), or
//! 3. a small JSON sidecar (`n_channels` + `sample_rate`) — the shape
//!    `nsi-store`'s own [`Json`](crate::json::Json) emits.
//!
//! ## Invariants
//!
//! - **std/core only**, no external dependencies; `int16` little-endian.
//! - The reader never loads the whole `.bin` (these files are routinely GBs): it
//!   seeks and reads only the requested `[start, start+count)` window in one
//!   bounded `read_exact`, mirroring [`OpenEphysReader`](crate::OpenEphysReader).

use std::fs;
use std::path::{Path, PathBuf};

use nsi_core::error::{NsiError, Result};

use crate::json::Json;

/// Channel count + sample rate for a raw `.bin` whose geometry is supplied
/// out-of-band (no sidecar), e.g. from CLI `--channels`/`--rate` flags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawGeometry {
    /// Number of interleaved channels.
    pub n_channels: u32,
    /// Sample rate, hertz.
    pub sample_rate_hz: f64,
}

impl RawGeometry {
    /// Builds a geometry hint from a channel count and sample rate.
    #[must_use]
    pub fn new(n_channels: u32, sample_rate_hz: f64) -> Self {
        Self {
            n_channels,
            sample_rate_hz,
        }
    }
}

/// Parsed SpikeGLX `.meta` sidecar (only the fields this crate needs).
///
/// A `.meta` is a flat list of `key=value` lines. We read the channel count
/// (`nSavedChans`) and the sample rate (`imSampRate` for an imec/Neuropixels
/// stream, or `niSampRate` for a NIDAQ stream — whichever is present), and
/// tolerate any number of extra keys and surrounding whitespace.
#[derive(Debug, Clone, PartialEq)]
pub struct SpikeGlxMeta {
    /// `nSavedChans` — number of channels saved (the interleave width).
    pub n_saved_chans: u32,
    /// `imSampRate` or `niSampRate` — sample rate in hertz.
    pub sample_rate_hz: f64,
}

impl SpikeGlxMeta {
    /// Parses the `key=value` lines of a SpikeGLX `.meta` file.
    ///
    /// Tolerant of blank lines, leading `~` on a key (SpikeGLX marks some keys
    /// that way), surrounding whitespace around keys/values, and any extra keys.
    /// Returns `None` if neither the channel count nor a sample-rate key is
    /// present / parseable.
    #[must_use]
    pub fn parse(text: &str) -> Option<SpikeGlxMeta> {
        let mut n_saved_chans: Option<u32> = None;
        let mut sample_rate_hz: Option<f64> = None;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (key, value) = match line.split_once('=') {
                Some((k, v)) => (k.trim().trim_start_matches('~').trim(), v.trim()),
                None => continue,
            };
            match key {
                "nSavedChans" => n_saved_chans = value.parse::<f64>().ok().map(|v| v as u32),
                // Either stream's rate key works; the first one we see wins, but
                // an imec rate is preferred if both somehow appear.
                "imSampRate" => sample_rate_hz = value.parse::<f64>().ok(),
                "niSampRate" if sample_rate_hz.is_none() => {
                    sample_rate_hz = value.parse::<f64>().ok()
                }
                _ => {}
            }
        }
        match (n_saved_chans, sample_rate_hz) {
            (Some(nc), Some(sr)) => Some(SpikeGlxMeta {
                n_saved_chans: nc,
                sample_rate_hz: sr,
            }),
            _ => None,
        }
    }

    /// Reads and parses a `.meta` file at `path`.
    #[must_use]
    pub fn read(path: &Path) -> Option<SpikeGlxMeta> {
        let text = fs::read_to_string(path).ok()?;
        SpikeGlxMeta::parse(&text)
    }
}

/// Reader for a raw interleaved `int16` `.bin` (SpikeGLX / Neuropixels, or any
/// plain binary recording) written little-endian and sample-major.
///
/// Streams in bounded memory: each [`read_interleaved`](Self::read_interleaved)
/// seeks to the requested window and reads only that slice, so the multi-GB
/// `.bin` is never loaded whole.
pub struct RawBinReader {
    bin_path: PathBuf,
    n_samples: u64,
    n_channels: u32,
    sample_rate_hz: f64,
}

impl RawBinReader {
    /// Opens the raw `.bin` at `bin_path`, resolving geometry from (in order) an
    /// explicit `geometry`, a SpikeGLX `.meta` sidecar, or a JSON sidecar with
    /// the same stem.
    ///
    /// Returns an error if no geometry can be determined (no `--channels`/`--rate`
    /// and no readable sidecar), or if the channel count is zero.
    pub fn open(bin_path: impl AsRef<Path>, geometry: Option<RawGeometry>) -> Result<Self> {
        let bin_path = bin_path.as_ref().to_path_buf();

        let geom = geometry
            .or_else(|| Self::geometry_from_meta(&bin_path))
            .or_else(|| Self::geometry_from_json(&bin_path))
            .ok_or(NsiError::Io(
                "raw .bin needs a .meta/.json sidecar or explicit channels+rate",
            ))?;
        if geom.n_channels == 0 {
            return Err(NsiError::Io("raw .bin has zero channels"));
        }

        let len = fs::metadata(&bin_path)
            .map_err(|_| NsiError::Io("stat raw .bin"))?
            .len();
        let n_samples = len / (geom.n_channels as u64 * 2);

        Ok(Self {
            bin_path,
            n_samples,
            n_channels: geom.n_channels,
            sample_rate_hz: geom.sample_rate_hz,
        })
    }

    /// The same-stem `.meta` path for a `.bin` (e.g. `rec.ap.bin` ->
    /// `rec.ap.meta`).
    #[must_use]
    pub fn meta_path_for(bin_path: &Path) -> PathBuf {
        bin_path.with_extension("meta")
    }

    /// Resolves geometry from a same-stem SpikeGLX `.meta`, if present.
    fn geometry_from_meta(bin_path: &Path) -> Option<RawGeometry> {
        let meta = SpikeGlxMeta::read(&Self::meta_path_for(bin_path))?;
        Some(RawGeometry::new(meta.n_saved_chans, meta.sample_rate_hz))
    }

    /// Resolves geometry from a same-stem JSON sidecar (`n_channels` +
    /// `sample_rate`), if present — the shape this crate's [`Json`] writes.
    fn geometry_from_json(bin_path: &Path) -> Option<RawGeometry> {
        let json_path = bin_path.with_extension("json");
        let text = fs::read_to_string(&json_path).ok()?;
        let j = Json::parse(&text)?;
        let nc = j.get("n_channels").and_then(Json::as_i64)? as u32;
        let sr = j.get("sample_rate").and_then(Json::as_f64)?;
        Some(RawGeometry::new(nc, sr))
    }

    /// Total samples-per-channel (`file_len / (n_channels * 2)`).
    #[must_use]
    pub fn n_samples(&self) -> u64 {
        self.n_samples
    }

    /// Channel count (the interleave width).
    #[must_use]
    pub fn n_channels(&self) -> u32 {
        self.n_channels
    }

    /// Sample rate, hertz.
    #[must_use]
    pub fn sample_rate_hz(&self) -> f64 {
        self.sample_rate_hz
    }

    /// Reads samples `[start, start+count)` (per channel) into a freshly
    /// allocated interleaved `i16` buffer (`out[s * n_channels + c]`). Reads only
    /// the requested window from disk (one seek + one `read_exact`); rows beyond
    /// end-of-file are returned as zeros.
    pub fn read_interleaved(&self, start: u64, count: usize) -> Result<Vec<i16>> {
        use std::io::{Read, Seek, SeekFrom};
        let nch = self.n_channels as usize;
        let mut out = vec![0i16; count * nch];
        if nch == 0 {
            return Ok(out);
        }
        let avail = self.n_samples.saturating_sub(start).min(count as u64) as usize;
        if avail == 0 {
            return Ok(out);
        }
        let mut f = fs::File::open(&self.bin_path).map_err(|_| NsiError::Io("open raw .bin"))?;
        f.seek(SeekFrom::Start(start * nch as u64 * 2))
            .map_err(|_| NsiError::Io("seek raw .bin"))?;
        let mut bytes = vec![0u8; avail * nch * 2];
        f.read_exact(&mut bytes)
            .map_err(|_| NsiError::Io("read raw .bin"))?;
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            out[i] = i16::from_le_bytes([pair[0], pair[1]]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn unique_path(tag: &str, ext: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "nsi-rawbin-{tag}-{}-{:?}.{ext}",
            std::process::id(),
            std::thread::current().id()
        ))
    }

    /// Writes `n_samples × n_channels` interleaved LE int16 to `path`, with
    /// `value(s, c) = s as i16 * scale + c as i16`.
    fn write_bin(path: &Path, n_channels: u32, n_samples: u64, scale: i16) {
        let mut f = fs::File::create(path).unwrap();
        let mut bytes = Vec::with_capacity((n_samples * n_channels as u64 * 2) as usize);
        for s in 0..n_samples {
            for c in 0..n_channels {
                let v = (s as i16).wrapping_mul(scale).wrapping_add(c as i16);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        f.write_all(&bytes).unwrap();
    }

    #[test]
    fn parses_realistic_spikeglx_meta() {
        // A representative SpikeGLX `.meta` excerpt: many keys, a `~`-prefixed
        // key, extra whitespace, and the imec sample rate as a float.
        let meta = "\
~imroTbl=(0,384)(0 0 0 500 250)
acqApLfSy=384,384,1
fileSizeBytes=122880000
imSampRate=30000.0048
nSavedChans=385
typeThis=imec
~snsChanMap=(384,384,1)(AP0;0:0)
";
        let parsed = SpikeGlxMeta::parse(meta).expect("meta must parse");
        assert_eq!(parsed.n_saved_chans, 385);
        assert!((parsed.sample_rate_hz - 30_000.0048).abs() < 1e-6);
    }

    #[test]
    fn meta_falls_back_to_ni_sample_rate() {
        let meta = "nSavedChans=8\nniSampRate=25000\nfoo=bar\n";
        let parsed = SpikeGlxMeta::parse(meta).unwrap();
        assert_eq!(parsed.n_saved_chans, 8);
        assert_eq!(parsed.sample_rate_hz, 25_000.0);
    }

    #[test]
    fn meta_missing_required_key_is_none() {
        assert!(SpikeGlxMeta::parse("imSampRate=30000\n").is_none());
        assert!(SpikeGlxMeta::parse("nSavedChans=8\n").is_none());
    }

    /// Round-trips a `.bin` + a realistic SpikeGLX-style `.meta`: write the
    /// binary, write the sidecar, open via the reader, and assert channel count,
    /// rate, sample count, and bit-exact sample values (full + partial windows).
    #[test]
    fn round_trips_bin_with_spikeglx_meta() {
        let bin = unique_path("spikeglx", "bin");
        let meta = RawBinReader::meta_path_for(&bin);
        let _ = fs::remove_file(&bin);
        let _ = fs::remove_file(&meta);

        let (n_ch, n_sm, scale) = (8u32, 200u64, 7i16);
        write_bin(&bin, n_ch, n_sm, scale);
        fs::write(
            &meta,
            "nSavedChans=8\nimSampRate=30000\ntypeThis=imec\nfileSizeBytes=3200\n",
        )
        .unwrap();

        let r = RawBinReader::open(&bin, None).unwrap();
        assert_eq!(r.n_channels(), n_ch);
        assert_eq!(r.sample_rate_hz(), 30_000.0);
        assert_eq!(r.n_samples(), n_sm);

        // Full read is bit-exact.
        let data = r.read_interleaved(0, n_sm as usize).unwrap();
        for s in 0..n_sm as usize {
            for c in 0..n_ch as usize {
                let got = data[s * n_ch as usize + c];
                assert_eq!(got, (s as i16).wrapping_mul(scale).wrapping_add(c as i16));
            }
        }
        // A mid-stream partial window reads only that slice and is still exact.
        let part = r.read_interleaved(150, 10).unwrap();
        for k in 0..10usize {
            let s = 150 + k;
            for c in 0..n_ch as usize {
                assert_eq!(
                    part[k * n_ch as usize + c],
                    (s as i16).wrapping_mul(scale).wrapping_add(c as i16)
                );
            }
        }
        // Reading past EOF yields zeros for the overhang.
        let tail = r.read_interleaved(n_sm - 2, 5).unwrap();
        for c in 0..n_ch as usize {
            assert_eq!(tail[2 * n_ch as usize + c], 0, "row past EOF must be zero");
        }
        let _ = fs::remove_file(&bin);
        let _ = fs::remove_file(&meta);
    }

    /// Explicit geometry (no sidecar) drives the reader, and the JSON sidecar
    /// fallback also resolves geometry.
    #[test]
    fn explicit_geometry_and_json_sidecar() {
        // (a) No sidecar: explicit geometry.
        let bin = unique_path("explicit", "bin");
        let _ = fs::remove_file(&bin);
        write_bin(&bin, 4, 16, 3);
        let r = RawBinReader::open(&bin, Some(RawGeometry::new(4, 20_000.0))).unwrap();
        assert_eq!(r.n_channels(), 4);
        assert_eq!(r.sample_rate_hz(), 20_000.0);
        assert_eq!(r.n_samples(), 16);
        let _ = fs::remove_file(&bin);

        // (b) JSON sidecar provides geometry when no .meta and no explicit hint.
        let bin = unique_path("jsonside", "bin");
        let json = bin.with_extension("json");
        let _ = fs::remove_file(&bin);
        let _ = fs::remove_file(&json);
        write_bin(&bin, 2, 10, 5);
        fs::write(&json, r#"{"n_channels":2,"sample_rate":1000.0}"#).unwrap();
        let r = RawBinReader::open(&bin, None).unwrap();
        assert_eq!(r.n_channels(), 2);
        assert_eq!(r.sample_rate_hz(), 1000.0);
        assert_eq!(r.n_samples(), 10);
        let _ = fs::remove_file(&bin);
        let _ = fs::remove_file(&json);
    }

    #[test]
    fn open_without_geometry_errors() {
        let bin = unique_path("nogeom", "bin");
        let _ = fs::remove_file(&bin);
        write_bin(&bin, 4, 8, 1);
        assert!(RawBinReader::open(&bin, None).is_err());
        let _ = fs::remove_file(&bin);
    }
}
