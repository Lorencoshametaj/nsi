//! Open Ephys "binary" format writer and reader.
//!
//! Layout written under `<root>/`:
//!
//! ```text
//! <root>/structure.oebin                              JSON manifest
//! <root>/continuous/NSI-100.0/continuous.dat          flat interleaved int16
//! ```
//!
//! `continuous.dat` is a headerless stream of little-endian `int16`, interleaved
//! sample-major: `[s0c0, s0c1, ..., s0cN, s1c0, ...]`. `structure.oebin`
//! describes the single continuous stream (sample rate, channel count, channel
//! names, `bit_volts`) in the schema SpikeInterface's `read_openephys` expects.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use nsi_core::device::{DeviceEvent, FrameSink};
use nsi_core::error::{NsiError, Result};
use nsi_core::frame::AcquisitionFrame;

use crate::json::{object, Json};
use crate::meta::RecordingMeta;
use crate::sink::WriterSink;

/// Folder name of the single continuous stream this writer emits.
const STREAM_FOLDER: &str = "NSI-100.0";

/// Streaming Open Ephys binary writer.
///
/// Appends interleaved `int16` samples directly to `continuous.dat` via a
/// buffered writer (constant memory). [`finish`](WriterSink::finish) flushes the
/// file and rewrites `structure.oebin` with the final sample count.
pub struct OpenEphysWriter {
    inner: Mutex<OeState>,
    root: PathBuf,
    meta: RecordingMeta,
}

struct OeState {
    dat: BufWriter<fs::File>,
    /// Reusable per-row scratch (`n_channels` interleaved `i16`).
    row: Vec<i16>,
    total_samples: u64,
    finished: bool,
}

impl OpenEphysWriter {
    /// Creates the Open Ephys folder tree at `root`, opens `continuous.dat`, and
    /// writes an initial `structure.oebin`.
    pub fn create(root: impl AsRef<Path>, meta: RecordingMeta) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let cont_dir = root.join("continuous").join(STREAM_FOLDER);
        fs::create_dir_all(&cont_dir).map_err(|_| NsiError::Io("create oe dir"))?;
        let dat = fs::File::create(cont_dir.join("continuous.dat"))
            .map_err(|_| NsiError::Io("create continuous.dat"))?;

        let nch = meta.n_channels as usize;
        let writer = Self {
            inner: Mutex::new(OeState {
                dat: BufWriter::new(dat),
                row: vec![0i16; nch],
                total_samples: 0,
                finished: false,
            }),
            root,
            meta,
        };
        writer.write_oebin(0)?;
        Ok(writer)
    }

    /// Path to the recording root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Writes `structure.oebin` describing the continuous stream.
    fn write_oebin(&self, num_samples: u64) -> Result<()> {
        let nch = self.meta.n_channels;
        let channels: Vec<Json> = (0..nch)
            .map(|i| {
                let name = self
                    .meta
                    .channel_names
                    .get(i as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("CH{}", i + 1));
                object([
                    ("channel_name", Json::Str(name)),
                    ("bit_volts", Json::Float(self.meta.bit_volts)),
                    ("units", Json::Str("uV".to_string())),
                ])
            })
            .collect();

        let continuous = object([
            ("folder_name", Json::Str(format!("{STREAM_FOLDER}/"))),
            ("sample_rate", Json::Float(self.meta.sample_rate_hz)),
            ("num_channels", Json::Int(nch as i64)),
            ("num_samples", Json::Int(num_samples as i64)),
            ("source_processor_name", Json::Str("NSI".to_string())),
            ("source_processor_id", Json::Int(100)),
            ("stream_name", Json::Str("NSI".to_string())),
            ("channels", Json::Array(channels)),
        ]);
        let oebin = object([
            ("GUI version", Json::Str("nsi-store-1.0".to_string())),
            ("continuous", Json::Array(vec![continuous])),
            ("events", Json::Array(vec![])),
            ("spikes", Json::Array(vec![])),
        ]);
        let mut f = fs::File::create(self.root.join("structure.oebin"))
            .map_err(|_| NsiError::Io("create oebin"))?;
        f.write_all(oebin.to_string().as_bytes())
            .map_err(|_| NsiError::Io("write oebin"))
    }

    /// Appends one frame's samples (interleaved `i16`) to `continuous.dat`.
    fn append_frame(&self, frame: &AcquisitionFrame<'_>) -> Result<()> {
        let mut st = self.inner.lock().map_err(|_| NsiError::Io("oe lock"))?;
        if st.finished {
            return Ok(());
        }
        let nch = self.meta.n_channels as usize;
        let nsm = frame.header().n_samples as usize;
        for s in 0..nsm {
            crate::sample_row_to_i16(frame, s, nch, &mut st.row);
            // Serialise the row to bytes, then write.
            let mut bytes = Vec::with_capacity(nch * 2);
            for &v in &st.row {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            st.dat
                .write_all(&bytes)
                .map_err(|_| NsiError::Io("write continuous.dat"))?;
            st.total_samples += 1;
        }
        Ok(())
    }
}

impl FrameSink for OpenEphysWriter {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let _ = self.append_frame(frame);
    }
    fn on_event(&self, _event: &DeviceEvent) {}
}

impl WriterSink for OpenEphysWriter {
    fn finish(&self) -> Result<()> {
        let mut st = self.inner.lock().map_err(|_| NsiError::Io("oe lock"))?;
        if st.finished {
            return Ok(());
        }
        st.dat.flush().map_err(|_| NsiError::Io("flush dat"))?;
        let total = st.total_samples;
        st.finished = true;
        drop(st);
        self.write_oebin(total)
    }

    fn samples_written(&self) -> u64 {
        self.inner.lock().map(|s| s.total_samples).unwrap_or(0)
    }
}

/// Reader for an Open Ephys binary recording written by [`OpenEphysWriter`]
/// (or a compatible Open Ephys export with a single continuous stream).
pub struct OpenEphysReader {
    dat_path: PathBuf,
    n_samples: u64,
    n_channels: u32,
    sample_rate_hz: f64,
}

impl OpenEphysReader {
    /// Opens a recording at `root`, parsing `structure.oebin` and locating the
    /// first continuous stream's `continuous.dat`.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let oebin_txt = fs::read_to_string(root.join("structure.oebin"))
            .map_err(|_| NsiError::Io("read oebin"))?;
        let oebin = Json::parse(&oebin_txt).ok_or(NsiError::Io("parse oebin"))?;
        let cont = oebin
            .get("continuous")
            .and_then(Json::as_array)
            .and_then(|a| a.first())
            .ok_or(NsiError::Io("oebin continuous"))?;

        let folder = cont
            .get("folder_name")
            .and_then(Json::as_str)
            .unwrap_or(STREAM_FOLDER);
        let n_channels = cont.get("num_channels").and_then(Json::as_i64).unwrap_or(0) as u32;
        let sample_rate_hz = cont.get("sample_rate").and_then(Json::as_f64).unwrap_or(0.0);
        let declared = cont.get("num_samples").and_then(Json::as_i64).unwrap_or(0) as u64;

        let dat_path = root.join("continuous").join(folder).join("continuous.dat");
        // Trust the file size if the manifest declared zero (open mid-recording).
        let n_samples = if declared > 0 {
            declared
        } else if n_channels > 0 {
            let len = fs::metadata(&dat_path).map(|m| m.len()).unwrap_or(0);
            len / (2 * n_channels as u64)
        } else {
            0
        };

        Ok(Self {
            dat_path,
            n_samples,
            n_channels,
            sample_rate_hz,
        })
    }

    /// Total samples-per-channel.
    #[must_use]
    pub fn n_samples(&self) -> u64 {
        self.n_samples
    }

    /// Channel count.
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
    /// allocated interleaved `i16` buffer. Out-of-range rows are zeros.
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
        let mut f = fs::File::open(&self.dat_path).map_err(|_| NsiError::Io("open dat"))?;
        f.seek(SeekFrom::Start(start * nch as u64 * 2))
            .map_err(|_| NsiError::Io("seek dat"))?;
        let mut bytes = vec![0u8; avail * nch * 2];
        f.read_exact(&mut bytes)
            .map_err(|_| NsiError::Io("read dat"))?;
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            out[i] = i16::from_le_bytes([pair[0], pair[1]]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_core::frame::{AcquisitionFrameHeader, Dtype, FrameKind};

    #[test]
    fn round_trips_through_reader() {
        let dir = std::env::temp_dir().join(format!("nsi-oe-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let meta = RecordingMeta::new(3, 20_000.0);
        let w = OpenEphysWriter::create(&dir, meta).unwrap();

        let nsm = 7u32;
        let mut payload = Vec::new();
        for s in 0..nsm {
            for c in 0..3 {
                let v = (s as i16) * 100 + c as i16;
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = 3;
        h.n_samples = nsm;
        let frame = AcquisitionFrame::new(&h, &payload).unwrap();
        w.on_frame(&frame);
        w.finish().unwrap();
        assert_eq!(w.samples_written(), 7);

        let r = OpenEphysReader::open(&dir).unwrap();
        assert_eq!(r.n_samples(), 7);
        assert_eq!(r.n_channels(), 3);
        assert_eq!(r.sample_rate_hz(), 20_000.0);
        let data = r.read_interleaved(0, 7).unwrap();
        for s in 0..7usize {
            for c in 0..3usize {
                assert_eq!(data[s * 3 + c], (s as i16) * 100 + c as i16);
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Writes several frames in sequence, then asserts the exact on-disk Open
    /// Ephys binary layout (`continuous.dat` is headerless interleaved LE int16
    /// of length `T*N*2`, `structure.oebin` manifest fields) and a full
    /// seq-ordered round-trip including channel geometry/names.
    #[test]
    fn multi_frame_layout_and_round_trip() {
        let dir = std::env::temp_dir().join(format!("nsi-oe-multi-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let nch = 5u16;
        let mut meta = RecordingMeta::new(nch as u32, 30_000.0);
        meta.bit_volts = 0.195;
        meta.channel_names = (0..nch).map(|i| format!("AP{}", i + 1)).collect();
        let w = OpenEphysWriter::create(&dir, meta).unwrap();

        // Frames 6 + 9 + 5 = 20 rows; value(row, ch) = row*100 + ch.
        let lens = [6u32, 9, 5];
        let mut next_row = 0i32;
        for &nsm in &lens {
            let mut payload = Vec::new();
            for _ in 0..nsm {
                for c in 0..nch {
                    let v = (next_row * 100 + c as i32) as i16;
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                next_row += 1;
            }
            let mut h = AcquisitionFrameHeader::zeroed();
            h.frame_kind = FrameKind::Acquisition as u8;
            h.dtype = Dtype::I16 as u8;
            h.n_channels = nch;
            h.n_samples = nsm;
            let frame = AcquisitionFrame::new(&h, &payload).unwrap();
            w.on_frame(&frame);
        }
        w.finish().unwrap();
        assert_eq!(w.samples_written(), 20);

        // --- On-disk layout assertions (Open Ephys binary spec) ---
        let dat_path = dir.join("continuous").join(STREAM_FOLDER).join("continuous.dat");
        let dat_len = fs::metadata(&dat_path).unwrap().len();
        assert_eq!(dat_len, 20 * nch as u64 * 2, "continuous.dat must be T*N*2 bytes");

        let oebin_txt = fs::read_to_string(dir.join("structure.oebin")).unwrap();
        let oebin = Json::parse(&oebin_txt).unwrap();
        let cont = oebin.get("continuous").unwrap().as_array().unwrap();
        assert_eq!(cont.len(), 1);
        let c0 = &cont[0];
        assert_eq!(c0.get("num_channels").unwrap().as_i64(), Some(nch as i64));
        assert_eq!(c0.get("num_samples").unwrap().as_i64(), Some(20));
        assert_eq!(c0.get("sample_rate").unwrap().as_f64(), Some(30_000.0));
        let chans = c0.get("channels").unwrap().as_array().unwrap();
        assert_eq!(chans.len(), nch as usize);
        assert_eq!(chans[0].get("channel_name").unwrap().as_str(), Some("AP1"));
        assert_eq!(chans[4].get("channel_name").unwrap().as_str(), Some("AP5"));
        assert_eq!(chans[0].get("bit_volts").unwrap().as_f64(), Some(0.195));

        // --- Full seq-ordered round-trip ---
        let r = OpenEphysReader::open(&dir).unwrap();
        assert_eq!(r.n_samples(), 20);
        assert_eq!(r.n_channels(), nch as u32);
        assert_eq!(r.sample_rate_hz(), 30_000.0);
        let data = r.read_interleaved(0, 20).unwrap();
        for row in 0..20usize {
            for c in 0..nch as usize {
                assert_eq!(
                    data[row * nch as usize + c],
                    (row as i32 * 100 + c as i32) as i16,
                    "row {row} ch {c}"
                );
            }
        }
        // Mid-stream partial read.
        let part = r.read_interleaved(11, 4).unwrap();
        for k in 0..4usize {
            let row = 11 + k;
            for c in 0..nch as usize {
                assert_eq!(part[k * nch as usize + c], (row as i32 * 100 + c as i32) as i16);
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
