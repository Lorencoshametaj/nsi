//! Zarr v2 store writer and reader (raw `<i2` chunks, no compression).
//!
//! Layout written under `<root>/`:
//!
//! ```text
//! <root>/.zgroup                 {"zarr_format":2}
//! <root>/.zattrs                 recording-level attributes
//! <root>/traces/.zarray          array metadata (shape, chunks, dtype <i2, ...)
//! <root>/traces/.zattrs          {"sample_rate":..., "channel_names":[...]}
//! <root>/traces/<i>.0            raw little-endian int16 chunk files
//! ```
//!
//! The `traces` array has shape `[n_samples, n_channels]`, chunked along the
//! time axis (`chunk_samples × n_channels`), dtype `<i2`, C order, `compressor:
//! null`, `filters: null`, `fill_value: 0`. Chunk file `i.0` holds time-rows
//! `[i*chunk_samples, (i+1)*chunk_samples)`; the final chunk is zero-padded to a
//! full chunk as Zarr v2 requires. This is exactly what `zarr-python` and
//! SpikeInterface's `read_zarr` expect.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use nsi_core::device::{DeviceEvent, FrameSink};
use nsi_core::error::{NsiError, Result};
use nsi_core::frame::AcquisitionFrame;

use crate::json::{object, Json};
use crate::meta::RecordingMeta;
use crate::sink::WriterSink;

/// Streaming Zarr v2 store writer.
///
/// Appends interleaved `int16` samples to fixed-size time-chunk files in
/// constant memory: a single `chunk_samples × n_channels` staging buffer is
/// reused, flushed to `traces/<i>.0` each time it fills. [`finish`](WriterSink::finish)
/// pads and flushes the final partial chunk and writes the `.zarray` metadata
/// with the final sample count.
pub struct ZarrWriter {
    inner: Mutex<ZarrState>,
    root: PathBuf,
    meta: RecordingMeta,
    chunk_samples: usize,
}

struct ZarrState {
    /// Reusable staging buffer for the current chunk, interleaved `i16`
    /// (`stage[s * n_channels + c]`).
    stage: Vec<i16>,
    /// Samples-per-channel already accumulated in `stage`.
    stage_fill: usize,
    /// Index of the next chunk file to write.
    chunk_index: u64,
    /// Total samples-per-channel flushed + staged.
    total_samples: u64,
    finished: bool,
}

impl ZarrWriter {
    /// Creates the store directory tree at `root` and writes the group-level
    /// metadata, returning a writer ready to consume frames.
    ///
    /// `chunk_samples` is the time-axis chunk length (samples per channel per
    /// chunk file); a typical value is the stream's `chunk_samples`.
    pub fn create(
        root: impl AsRef<Path>,
        meta: RecordingMeta,
        chunk_samples: usize,
    ) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let traces = root.join("traces");
        fs::create_dir_all(&traces).map_err(|_| NsiError::Io("create zarr dir"))?;

        // .zgroup (root)
        write_json(&root.join(".zgroup"), &object([("zarr_format", Json::Int(2))]))?;
        // .zattrs (root): mark this as a recording group.
        write_json(
            &root.join(".zattrs"),
            &object([("nsi_format", Json::Str("nsi-zarr-v1".to_string()))]),
        )?;
        // traces/.zattrs: sample rate + channel names (SpikeInterface reads these).
        let names: Vec<Json> = if meta.channel_names.is_empty() {
            (0..meta.n_channels)
                .map(|i| Json::Str(format!("CH{}", i + 1)))
                .collect()
        } else {
            meta.channel_names.iter().cloned().map(Json::Str).collect()
        };
        write_json(
            &traces.join(".zattrs"),
            &object([
                ("sample_rate", Json::Float(meta.sample_rate_hz)),
                ("gain_to_uV", Json::Float(meta.bit_volts)),
                ("channel_names", Json::Array(names)),
            ]),
        )?;

        let stage = vec![0i16; chunk_samples * meta.n_channels as usize];
        let writer = Self {
            inner: Mutex::new(ZarrState {
                stage,
                stage_fill: 0,
                chunk_index: 0,
                total_samples: 0,
                finished: false,
            }),
            root,
            meta,
            chunk_samples,
        };
        // Write an initial .zarray (shape grows on finish).
        writer.write_zarray(0)?;
        Ok(writer)
    }

    /// Path to the store root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Writes `traces/.zarray` with the given total sample count (time rows).
    fn write_zarray(&self, total_samples: u64) -> Result<()> {
        let nch = self.meta.n_channels as i64;
        let zarray = object([
            ("zarr_format", Json::Int(2)),
            (
                "shape",
                Json::Array(vec![Json::Int(total_samples as i64), Json::Int(nch)]),
            ),
            (
                "chunks",
                Json::Array(vec![Json::Int(self.chunk_samples as i64), Json::Int(nch)]),
            ),
            ("dtype", Json::Str("<i2".to_string())),
            ("compressor", Json::Null),
            ("filters", Json::Null),
            ("fill_value", Json::Int(0)),
            ("order", Json::Str("C".to_string())),
            ("zarr_format", Json::Int(2)),
        ]);
        write_json(&self.root.join("traces").join(".zarray"), &zarray)
    }

    /// Flushes the staging buffer (zero-padded to a full chunk) to its chunk
    /// file and advances the chunk index.
    fn flush_chunk(&self, st: &mut ZarrState) -> Result<()> {
        // Zero-pad the tail of a partial final chunk.
        for v in &mut st.stage[st.stage_fill * self.meta.n_channels as usize..] {
            *v = 0;
        }
        let mut bytes = Vec::with_capacity(st.stage.len() * 2);
        for v in &st.stage {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let name = format!("{}.0", st.chunk_index);
        let path = self.root.join("traces").join(name);
        fs::write(&path, &bytes).map_err(|_| NsiError::Io("write zarr chunk"))?;
        st.chunk_index += 1;
        st.stage_fill = 0;
        Ok(())
    }

    /// Appends one frame's samples (converted to interleaved `i16`) to the
    /// staging buffer, flushing full chunks as they fill.
    fn append_frame(&self, frame: &AcquisitionFrame<'_>) -> Result<()> {
        let mut st = self.inner.lock().map_err(|_| NsiError::Io("zarr lock"))?;
        if st.finished {
            return Ok(());
        }
        let nch = self.meta.n_channels as usize;
        let nsm = frame.header().n_samples as usize;
        for s in 0..nsm {
            let dst = st.stage_fill * nch;
            crate::sample_row_to_i16(frame, s, nch, &mut st.stage[dst..dst + nch]);
            st.stage_fill += 1;
            st.total_samples += 1;
            if st.stage_fill == self.chunk_samples {
                self.flush_chunk(&mut st)?;
            }
        }
        Ok(())
    }
}

impl FrameSink for ZarrWriter {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let _ = self.append_frame(frame);
    }
    fn on_event(&self, _event: &DeviceEvent) {}
}

impl WriterSink for ZarrWriter {
    fn finish(&self) -> Result<()> {
        let mut st = self.inner.lock().map_err(|_| NsiError::Io("zarr lock"))?;
        if st.finished {
            return Ok(());
        }
        if st.stage_fill > 0 {
            self.flush_chunk(&mut st)?;
        }
        let total = st.total_samples;
        st.finished = true;
        drop(st);
        self.write_zarray(total)
    }

    fn samples_written(&self) -> u64 {
        self.inner.lock().map(|s| s.total_samples).unwrap_or(0)
    }
}

/// Reader for a Zarr v2 store written by [`ZarrWriter`] (or a compatible
/// zarr-python store with raw `<i2`, C-order, `compressor: null`).
pub struct ZarrReader {
    root: PathBuf,
    n_samples: u64,
    n_channels: u32,
    chunk_samples: usize,
    sample_rate_hz: f64,
}

impl ZarrReader {
    /// Opens a Zarr store at `root`, parsing `traces/.zarray` + `.zattrs`.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let traces = root.join("traces");
        let zarray_txt = fs::read_to_string(traces.join(".zarray"))
            .map_err(|_| NsiError::Io("read .zarray"))?;
        let zarray = Json::parse(&zarray_txt).ok_or(NsiError::Io("parse .zarray"))?;

        let shape = zarray
            .get("shape")
            .and_then(Json::as_array)
            .ok_or(NsiError::Io("zarray shape"))?;
        let n_samples = shape.first().and_then(Json::as_i64).unwrap_or(0) as u64;
        let n_channels = shape.get(1).and_then(Json::as_i64).unwrap_or(0) as u32;
        let chunks = zarray
            .get("chunks")
            .and_then(Json::as_array)
            .ok_or(NsiError::Io("zarray chunks"))?;
        let chunk_samples = chunks.first().and_then(Json::as_i64).unwrap_or(0) as usize;

        let sample_rate_hz = fs::read_to_string(traces.join(".zattrs"))
            .ok()
            .and_then(|t| Json::parse(&t))
            .and_then(|j| j.get("sample_rate").and_then(Json::as_f64))
            .unwrap_or(0.0);

        Ok(Self {
            root,
            n_samples,
            n_channels,
            chunk_samples,
            sample_rate_hz,
        })
    }

    /// Total samples-per-channel in the recording.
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
    /// allocated interleaved `i16` buffer (`out[s * n_channels + c]`).
    ///
    /// Reads across chunk-file boundaries; out-of-range rows are returned as
    /// zeros (matching the store's `fill_value`).
    pub fn read_interleaved(&self, start: u64, count: usize) -> Result<Vec<i16>> {
        let nch = self.n_channels as usize;
        let mut out = vec![0i16; count * nch];
        if self.chunk_samples == 0 {
            return Ok(out);
        }
        for i in 0..count {
            let row = start + i as u64;
            if row >= self.n_samples {
                continue;
            }
            let chunk = row / self.chunk_samples as u64;
            let within = (row % self.chunk_samples as u64) as usize;
            let data = self.load_chunk(chunk)?;
            let src = within * nch;
            if src + nch <= data.len() {
                out[i * nch..i * nch + nch].copy_from_slice(&data[src..src + nch]);
            }
        }
        Ok(out)
    }

    /// Loads and decodes one raw `<i2` chunk file into interleaved `i16`.
    fn load_chunk(&self, chunk: u64) -> Result<Vec<i16>> {
        let path = self.root.join("traces").join(format!("{chunk}.0"));
        let bytes = fs::read(&path).map_err(|_| NsiError::Io("read zarr chunk"))?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.chunks_exact(2) {
            out.push(i16::from_le_bytes([pair[0], pair[1]]));
        }
        Ok(out)
    }
}

fn write_json(path: &Path, value: &Json) -> Result<()> {
    let mut f = fs::File::create(path).map_err(|_| NsiError::Io("create json"))?;
    f.write_all(value.to_string().as_bytes())
        .map_err(|_| NsiError::Io("write json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_core::frame::{AcquisitionFrameHeader, Dtype, FrameKind};

    fn i16_frame_header(nch: u16, nsm: u32) -> AcquisitionFrameHeader {
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = nch;
        h.n_samples = nsm;
        h
    }

    #[test]
    fn round_trips_through_reader() {
        let dir = std::env::temp_dir().join(format!("nsi-zarr-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let meta = RecordingMeta::new(2, 30_000.0);
        let w = ZarrWriter::create(&dir, meta, 4).unwrap();

        // 10 samples × 2 channels, interleaved i16; value = sample*10 + channel
        let nsm = 10u32;
        let mut payload = Vec::new();
        for s in 0..nsm {
            for c in 0..2 {
                let v = (s as i16) * 10 + c as i16;
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        let h = i16_frame_header(2, nsm);
        let frame = AcquisitionFrame::new(&h, &payload).unwrap();
        w.on_frame(&frame);
        w.finish().unwrap();
        assert_eq!(w.samples_written(), 10);

        let r = ZarrReader::open(&dir).unwrap();
        assert_eq!(r.n_samples(), 10);
        assert_eq!(r.n_channels(), 2);
        assert_eq!(r.sample_rate_hz(), 30_000.0);
        let data = r.read_interleaved(0, 10).unwrap();
        for s in 0..10usize {
            assert_eq!(data[s * 2], (s as i16) * 10);
            assert_eq!(data[s * 2 + 1], (s as i16) * 10 + 1);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Writes several frames in sequence across multiple chunks, then asserts
    /// the exact on-disk Zarr v2 layout (chunk file names, sizes, zero-padded
    /// final chunk, `.zgroup`/`.zarray` JSON) and a full seq-ordered round-trip.
    #[test]
    fn multi_frame_layout_and_round_trip() {
        let dir = std::env::temp_dir().join(format!("nsi-zarr-multi-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let nch = 4u16;
        let chunk = 8usize; // time-rows per chunk file
        let meta = RecordingMeta::new(nch as u32, 25_000.0);
        let w = ZarrWriter::create(&dir, meta, chunk).unwrap();

        // Three frames of differing lengths: 5 + 8 + 7 = 20 rows total.
        // Global value(row, ch) = row * 100 + ch, so we can verify seq order.
        let lens = [5u32, 8, 7];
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
            let h = i16_frame_header(nch, nsm);
            let frame = AcquisitionFrame::new(&h, &payload).unwrap();
            w.on_frame(&frame);
        }
        w.finish().unwrap();
        assert_eq!(w.samples_written(), 20);

        // --- On-disk layout assertions (Zarr v2 spec) ---
        // .zgroup
        let zgroup = fs::read_to_string(dir.join(".zgroup")).unwrap();
        assert_eq!(Json::parse(&zgroup).unwrap().get("zarr_format").unwrap().as_i64(), Some(2));

        // .zarray: shape [20,4], chunks [8,4], <i2, C, null compressor/filters, fill 0.
        let za_txt = fs::read_to_string(dir.join("traces").join(".zarray")).unwrap();
        let za = Json::parse(&za_txt).unwrap();
        assert_eq!(za.get("zarr_format").unwrap().as_i64(), Some(2));
        assert_eq!(za.get("dtype").unwrap().as_str(), Some("<i2"));
        assert_eq!(za.get("order").unwrap().as_str(), Some("C"));
        assert_eq!(za.get("compressor"), Some(&Json::Null));
        assert_eq!(za.get("filters"), Some(&Json::Null));
        assert_eq!(za.get("fill_value").unwrap().as_i64(), Some(0));
        let shape = za.get("shape").unwrap().as_array().unwrap();
        assert_eq!(shape[0].as_i64(), Some(20));
        assert_eq!(shape[1].as_i64(), Some(nch as i64));
        let chunks = za.get("chunks").unwrap().as_array().unwrap();
        assert_eq!(chunks[0].as_i64(), Some(chunk as i64));
        assert_eq!(chunks[1].as_i64(), Some(nch as i64));

        // 20 rows / 8 per chunk => 3 chunk files: 0.0, 1.0, 2.0.
        // Each chunk file is exactly chunk*nch*2 bytes (final chunk zero-padded).
        let chunk_bytes = chunk * nch as usize * 2;
        for i in 0..3 {
            let p = dir.join("traces").join(format!("{i}.0"));
            let md = fs::metadata(&p).unwrap_or_else(|_| panic!("missing chunk {i}.0"));
            assert_eq!(md.len() as usize, chunk_bytes, "chunk {i}.0 must be full size");
        }
        // No stray 3.0 chunk.
        assert!(!dir.join("traces").join("3.0").exists());

        // Final chunk holds rows [16,20); rows [20,24) are zero padding.
        let last = fs::read(dir.join("traces").join("2.0")).unwrap();
        let mut vals = Vec::new();
        for pair in last.chunks_exact(2) {
            vals.push(i16::from_le_bytes([pair[0], pair[1]]));
        }
        // Row 19 (last real) ch3 = 19*100+3 = 1903.
        let row19_ch3 = vals[(19 - 16) * nch as usize + 3];
        assert_eq!(row19_ch3, 1903);
        // Padding rows must be zero.
        for v in &vals[(20 - 16) * nch as usize..] {
            assert_eq!(*v, 0);
        }

        // --- Full seq-ordered round-trip through the reader ---
        let r = ZarrReader::open(&dir).unwrap();
        assert_eq!(r.n_samples(), 20);
        assert_eq!(r.n_channels(), nch as u32);
        assert_eq!(r.sample_rate_hz(), 25_000.0);
        let data = r.read_interleaved(0, 20).unwrap();
        for row in 0..20usize {
            for c in 0..nch as usize {
                let got = data[row * nch as usize + c];
                assert_eq!(got, (row as i32 * 100 + c as i32) as i16, "row {row} ch {c}");
            }
        }
        // Partial read crossing a chunk boundary (rows 6..12).
        let part = r.read_interleaved(6, 6).unwrap();
        for k in 0..6usize {
            let row = 6 + k;
            for c in 0..nch as usize {
                assert_eq!(part[k * nch as usize + c], (row as i32 * 100 + c as i32) as i16);
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// A planar (channel-major) f32 source frame is converted to interleaved
    /// `i16` on disk and round-trips, exercising the dtype + layout conversion.
    #[test]
    fn planar_f32_source_converts_to_i16() {
        let dir = std::env::temp_dir().join(format!("nsi-zarr-f32-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let nch = 2usize;
        let nsm = 4usize;
        let meta = RecordingMeta::new(nch as u32, 1_000.0);
        let w = ZarrWriter::create(&dir, meta, 4).unwrap();

        // Planar f32: [ch0:t0..t3][ch1:t0..t3]. f32 is scaled by i16::MAX.
        // Use small fractions so the expected i16 is exact-ish.
        let f = |row: usize, c: usize| (row as f32 + c as f32 * 0.5) / 100.0;
        let mut payload = Vec::new();
        for c in 0..nch {
            for row in 0..nsm {
                payload.extend_from_slice(&f(row, c).to_le_bytes());
            }
        }
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::F32 as u8;
        h.flags = nsi_core::frame::FrameFlags::PLANAR.bits();
        h.n_channels = nch as u16;
        h.n_samples = nsm as u32;
        let frame = AcquisitionFrame::new(&h, &payload).unwrap();
        w.on_frame(&frame);
        w.finish().unwrap();

        let r = ZarrReader::open(&dir).unwrap();
        let data = r.read_interleaved(0, nsm).unwrap();
        for row in 0..nsm {
            for c in 0..nch {
                let expected = (f(row, c) * i16::MAX as f32).round() as i16;
                assert_eq!(data[row * nch + c], expected, "row {row} ch {c}");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
