//! Format-agnostic recording source backed by an nsi-store reader.

use std::path::{Path, PathBuf};

use nsi_core::error::{NsiError, Result};
use nsi_store::{OpenEphysReader, RawBinReader, RawGeometry, ZarrReader};

/// Which on-disk format a recording is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceFormat {
    /// A Zarr v2 store (`.zarray`/`.zattrs` + raw `<i2` chunks).
    Zarr,
    /// An Open Ephys binary recording (`structure.oebin` + `continuous.dat`).
    OpenEphys,
    /// A raw SpikeGLX / Neuropixels interleaved `int16` `.bin` (geometry from a
    /// same-stem `.meta`/`.json` sidecar, or supplied explicitly).
    RawBin,
}

impl SourceFormat {
    /// Best-effort detection from the path:
    ///
    /// - a directory holding `structure.oebin` ⇒ [`OpenEphys`](Self::OpenEphys);
    /// - a directory holding `traces/.zarray` ⇒ [`Zarr`](Self::Zarr);
    /// - a regular file with a `.bin`/`.dat` extension ⇒ [`RawBin`](Self::RawBin).
    #[must_use]
    pub fn detect(path: &Path) -> Option<SourceFormat> {
        if path.join("structure.oebin").exists() {
            Some(SourceFormat::OpenEphys)
        } else if path.join("traces").join(".zarray").exists() {
            Some(SourceFormat::Zarr)
        } else if is_raw_bin_path(path) {
            Some(SourceFormat::RawBin)
        } else {
            None
        }
    }
}

/// Whether `path` looks like a raw binary recording file (a regular file whose
/// extension is `bin` or `dat`, case-insensitively).
fn is_raw_bin_path(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) => ext.eq_ignore_ascii_case("bin") || ext.eq_ignore_ascii_case("dat"),
        None => false,
    }
}

/// A recording opened for replay: wraps the format-specific reader behind a
/// uniform `read_interleaved` interface.
pub struct RecordingSource {
    inner: Inner,
    root: PathBuf,
}

enum Inner {
    Zarr(ZarrReader),
    OpenEphys(OpenEphysReader),
    RawBin(RawBinReader),
}

impl RecordingSource {
    /// Opens `root` in the given format (or auto-detects when `format` is
    /// `None`). For a raw `.bin`, geometry comes from a same-stem `.meta`/`.json`
    /// sidecar; use [`open_with_geometry`](Self::open_with_geometry) to supply it
    /// explicitly.
    pub fn open(root: impl AsRef<Path>, format: Option<SourceFormat>) -> Result<Self> {
        Self::open_with_geometry(root, format, None)
    }

    /// Opens `root`, optionally forcing a `format` and supplying an explicit raw
    /// `(n_channels, sample_rate_hz)` geometry for a [`SourceFormat::RawBin`]
    /// source that has no sidecar (e.g. CLI `--channels`/`--rate`).
    ///
    /// `geometry` is ignored for the Zarr / Open Ephys formats (which are
    /// self-describing).
    pub fn open_with_geometry(
        root: impl AsRef<Path>,
        format: Option<SourceFormat>,
        geometry: Option<RawGeometry>,
    ) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let fmt = format
            .or_else(|| SourceFormat::detect(&root))
            .ok_or(NsiError::Io("unrecognised recording format"))?;
        let inner = match fmt {
            SourceFormat::Zarr => Inner::Zarr(ZarrReader::open(&root)?),
            SourceFormat::OpenEphys => Inner::OpenEphys(OpenEphysReader::open(&root)?),
            SourceFormat::RawBin => Inner::RawBin(RawBinReader::open(&root, geometry)?),
        };
        Ok(Self { inner, root })
    }

    /// Path to the recording root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Total samples-per-channel in the recording.
    #[must_use]
    pub fn n_samples(&self) -> u64 {
        match &self.inner {
            Inner::Zarr(r) => r.n_samples(),
            Inner::OpenEphys(r) => r.n_samples(),
            Inner::RawBin(r) => r.n_samples(),
        }
    }

    /// Channel count.
    #[must_use]
    pub fn n_channels(&self) -> u32 {
        match &self.inner {
            Inner::Zarr(r) => r.n_channels(),
            Inner::OpenEphys(r) => r.n_channels(),
            Inner::RawBin(r) => r.n_channels(),
        }
    }

    /// Sample rate, hertz.
    #[must_use]
    pub fn sample_rate_hz(&self) -> f64 {
        match &self.inner {
            Inner::Zarr(r) => r.sample_rate_hz(),
            Inner::OpenEphys(r) => r.sample_rate_hz(),
            Inner::RawBin(r) => r.sample_rate_hz(),
        }
    }

    /// Reads samples `[start, start+count)` (per channel) as interleaved `i16`.
    pub fn read_interleaved(&self, start: u64, count: usize) -> Result<Vec<i16>> {
        match &self.inner {
            Inner::Zarr(r) => r.read_interleaved(start, count),
            Inner::OpenEphys(r) => r.read_interleaved(start, count),
            Inner::RawBin(r) => r.read_interleaved(start, count),
        }
    }
}
