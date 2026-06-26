//! The file-replay [`NeuralDevice`].

use std::path::PathBuf;
use std::time::{Duration, Instant};

use nsi_core::clock::{ClockInfo, ClockSource};
use nsi_core::device::{
    Capabilities, DeviceDescriptor, DeviceEvent, Electrode, Features, FrameSink, Geometry,
    NeuralDevice, Position3D, StreamConfig,
};
use nsi_core::error::{NsiError, Result};
use nsi_core::frame::{
    AcquisitionFrame, AcquisitionFrameHeader, Dtype, FrameKind, SYNC_UNCERTAINTY_EXACT,
};
use nsi_core::stim::{StimAck, StimulationCommand};
use nsi_core::version::Version;

use nsi_store::RawGeometry;

use crate::source::{RecordingSource, SourceFormat};

/// Domain id owned by a replay device.
const FILE_DOMAIN_ID: u16 = 0;
/// Stream id handed out on `open`.
const FILE_STREAM_ID: u32 = 1;

/// Configuration for a [`FileReplayDevice`].
#[derive(Debug, Clone, PartialEq)]
pub struct FileReplayConfig {
    /// Path to the recording root.
    pub path: PathBuf,
    /// On-disk format, or `None` to auto-detect.
    pub format: Option<SourceFormat>,
    /// Explicit `(n_channels, sample_rate_hz)` for a raw `.bin`
    /// ([`SourceFormat::RawBin`]) with no sidecar, or `None` to take geometry
    /// from a `.meta`/`.json` sidecar. Ignored for self-describing formats.
    pub raw_geometry: Option<RawGeometry>,
    /// Samples-per-channel per emitted frame.
    pub chunk_samples: u32,
    /// Replay speed multiplier (`1.0` = real time). `0.0` = as fast as possible
    /// (no pacing). Stored as milli-units to keep config comparisons simple.
    pub speed_milli: u64,
    /// Rewind to the start at end-of-recording instead of stopping.
    pub loop_playback: bool,
    /// Device id stamped into descriptor and frame headers.
    pub device_id: u32,
    /// Maximum number of frames to deliver from [`start`](FileReplayDevice::start)
    /// before stopping, or `0` for "no cap" (stream the whole recording, or run
    /// forever when [`loop_playback`](Self::loop_playback) is set). Primarily a
    /// test affordance so a looping replay terminates deterministically.
    pub max_frames: u64,
}

impl FileReplayConfig {
    /// A real-time, non-looping replay of the recording at `path`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            format: None,
            raw_geometry: None,
            chunk_samples: 1024,
            speed_milli: 1_000,
            loop_playback: false,
            device_id: 0xF11E_0001,
            max_frames: 0,
        }
    }
}

/// Lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Opened,
    Started,
}

/// A [`NeuralDevice`] that replays a recording from disk.
///
/// Construct with [`FileReplayDevice::open_recording`] (which reads the
/// recording metadata to build the descriptor/capabilities), then drive it
/// through the standard lifecycle. After `start`, call
/// [`emit_next`](Self::emit_next) to deliver the next chunk; it paces to
/// wall-clock time per the configured speed multiplier.
pub struct FileReplayDevice {
    config: FileReplayConfig,
    source: RecordingSource,
    descriptor: DeviceDescriptor,
    capabilities: Capabilities,
    state: State,

    // Pre-allocated emit scratch (sized in `open`).
    header: AcquisitionFrameHeader,
    payload: Vec<u8>,
    n_channels: u32,
    sample_rate_hz: f64,

    // Replay cursors.
    sample_cursor: u64,
    seq: u64,
    /// Frames delivered since `start` (for the `max_frames` cap).
    frames_emitted: u64,
    start_instant: Option<Instant>,
}

impl FileReplayDevice {
    /// Opens the recording named by `config`, reads its metadata, and builds a
    /// device whose descriptor/capabilities reflect the recording.
    pub fn open_recording(config: FileReplayConfig) -> Result<Self> {
        let source =
            RecordingSource::open_with_geometry(&config.path, config.format, config.raw_geometry)?;
        let n_channels = source.n_channels();
        let sample_rate_hz = source.sample_rate_hz();
        if n_channels == 0 {
            return Err(NsiError::Io("recording has zero channels"));
        }

        let descriptor = DeviceDescriptor {
            device_id: config.device_id,
            vendor: "nsi".to_string(),
            model: "file-replay".to_string(),
            serial: "FILE-0000".to_string(),
            version: Version::CORE_V0,
            geometry: Self::linear_geometry(n_channels),
        };
        let rate_milli = (sample_rate_hz * 1000.0).round() as u64;
        let capabilities = Capabilities {
            core_version: Version::CORE_V0,
            max_channels: n_channels,
            sample_rates_milli_hz: vec![rate_milli],
            dtypes: vec![Dtype::I16],
            stim: None,
            clock_sources: vec![ClockSource::DeviceFree],
            features: Features::EMPTY,
            extensions: Vec::new(),
        };

        Ok(Self {
            config,
            source,
            descriptor,
            capabilities,
            state: State::Opened,
            header: AcquisitionFrameHeader::zeroed(),
            payload: Vec::new(),
            n_channels,
            sample_rate_hz,
            sample_cursor: 0,
            seq: 0,
            frames_emitted: 0,
            start_instant: None,
        })
    }

    /// A trivial linear geometry: `n` contacts at 20 µm pitch, identity map.
    fn linear_geometry(n: u32) -> Geometry {
        let mut electrodes = Vec::with_capacity(n as usize);
        let mut channel_map = Vec::with_capacity(n as usize);
        for i in 0..n {
            electrodes.push(Electrode {
                contact_id: i,
                position: Position3D {
                    x: 0.0,
                    y: i as f32 * 20.0,
                    z: 0.0,
                },
                shank: 0,
                well: 0,
            });
            channel_map.push(i);
        }
        Geometry {
            electrodes,
            channel_map,
        }
    }

    /// Total samples-per-channel in the recording.
    #[must_use]
    pub fn n_samples(&self) -> u64 {
        self.source.n_samples()
    }

    /// Reads the next chunk, fills the reusable header + payload, and delivers a
    /// borrowed frame to `sink`. Paces to wall-clock per the speed multiplier.
    ///
    /// Returns `Ok(true)` if a frame was delivered, `Ok(false)` at
    /// end-of-recording (unless [`FileReplayConfig::loop_playback`] is set, in
    /// which case it rewinds and delivers from the start) or once the configured
    /// [`max_frames`](FileReplayConfig::max_frames) cap is reached.
    pub fn emit_next(&mut self, sink: &dyn FrameSink) -> Result<bool> {
        if self.state != State::Started {
            return Err(NsiError::InvalidState("emit_next before start"));
        }
        if self.config.max_frames != 0 && self.frames_emitted >= self.config.max_frames {
            return Ok(false);
        }
        let total = self.source.n_samples();
        if self.sample_cursor >= total {
            if self.config.loop_playback && total > 0 {
                self.sample_cursor = 0;
            } else {
                return Ok(false);
            }
        }

        let remaining = (total - self.sample_cursor) as usize;
        let chunk = (self.config.chunk_samples as usize).min(remaining);

        // Read interleaved i16 from the recording and pack into the payload.
        let samples = self.source.read_interleaved(self.sample_cursor, chunk)?;
        self.payload.clear();
        self.payload.reserve(samples.len() * 2);
        for v in &samples {
            self.payload.extend_from_slice(&v.to_le_bytes());
        }

        // Pace to wall-clock time before delivering, if configured.
        self.pace(chunk);

        // Fill the header for this chunk.
        self.header.seq = self.seq;
        self.header.n_samples = chunk as u32;
        self.header.device_clock_ts = self.sample_cursor;
        self.header.t_mono_ns = self.t_mono_ns_for(self.sample_cursor);
        self.seq += 1;
        self.sample_cursor += chunk as u64;
        self.frames_emitted += 1;

        let frame = AcquisitionFrame::new(&self.header, &self.payload)?;
        sink.on_frame(&frame);
        Ok(true)
    }

    /// Number of frames delivered since the most recent `start`.
    #[must_use]
    pub fn frames_emitted(&self) -> u64 {
        self.frames_emitted
    }

    /// Drives the **entire** recording to `sink` on the calling thread, paced to
    /// wall-clock time per the speed multiplier, then stops.
    ///
    /// This is the blocking, all-in-one streaming drive: it requires the device
    /// to already be [`start`](NeuralDevice::start)ed (so the `Started` event has
    /// fired), pumps [`emit_next`](Self::emit_next) until end-of-recording (or the
    /// [`max_frames`](FileReplayConfig::max_frames) cap, or — for an uncapped
    /// looping replay — forever), then returns the number of frames delivered.
    /// The caller still owns the [`stop`](NeuralDevice::stop) transition, mirroring
    /// the [`emit_next`] pull model the rest of the stack uses.
    pub fn stream_to(&mut self, sink: &dyn FrameSink) -> Result<u64> {
        if self.state != State::Started {
            return Err(NsiError::InvalidState("stream_to before start"));
        }
        let before = self.frames_emitted;
        while self.emit_next(sink)? {}
        Ok(self.frames_emitted - before)
    }

    /// Common-base nanoseconds for a sample index, derived from the sample rate.
    fn t_mono_ns_for(&self, sample_index: u64) -> u64 {
        if self.sample_rate_hz > 0.0 {
            (sample_index as f64 * 1.0e9 / self.sample_rate_hz).round() as u64
        } else {
            0
        }
    }

    /// Sleeps until the wall-clock time at which `sample_cursor` should play,
    /// scaled by the speed multiplier. No-op when speed is `0` (max speed).
    fn pace(&mut self, _chunk: usize) {
        let speed = self.config.speed_milli;
        if speed == 0 || self.sample_rate_hz <= 0.0 {
            return;
        }
        let start = *self.start_instant.get_or_insert_with(Instant::now);
        // Wall-clock target for the *start* of this chunk.
        let media_secs = self.sample_cursor as f64 / self.sample_rate_hz;
        let scaled = media_secs * 1000.0 / speed as f64;
        let target = start + Duration::from_secs_f64(scaled.max(0.0));
        let now = Instant::now();
        if target > now {
            std::thread::sleep(target - now);
        }
    }
}

impl NeuralDevice for FileReplayDevice {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn open(&mut self, cfg: &StreamConfig) -> Result<()> {
        if self.state == State::Started {
            return Err(NsiError::InvalidState("open while started"));
        }
        if !Version::CORE_V0.is_compatible_with(cfg.version) {
            return Err(NsiError::VersionMismatch {
                required: cfg.version,
                offered: Version::CORE_V0,
            });
        }
        if cfg.n_channels != self.n_channels {
            return Err(NsiError::ConfigRejected(
                "n_channels must match the recording",
            ));
        }
        if cfg.dtype != Dtype::I16 {
            return Err(NsiError::ConfigRejected("recording dtype is i16"));
        }
        let chunk = if cfg.chunk_samples > 0 {
            cfg.chunk_samples
        } else {
            self.config.chunk_samples
        };
        self.config.chunk_samples = chunk;

        let mut header = AcquisitionFrameHeader::zeroed();
        header.frame_kind = FrameKind::Acquisition as u8;
        header.dtype = Dtype::I16 as u8;
        header.domain_id = FILE_DOMAIN_ID;
        header.n_channels = self.n_channels as u16;
        header.device_id = self.config.device_id;
        header.stream_id = FILE_STREAM_ID;
        header.sync_uncertainty_ns = SYNC_UNCERTAINTY_EXACT;
        self.header = header;
        self.payload = vec![0u8; chunk as usize * self.n_channels as usize * 2];

        self.sample_cursor = 0;
        self.seq = 0;
        self.frames_emitted = 0;
        self.start_instant = None;
        self.state = State::Opened;
        Ok(())
    }

    /// Begins streaming. Transitions to the started state, resets the replay
    /// cursors + wall-clock pacing origin, and emits a [`DeviceEvent::Started`].
    ///
    /// Per the [`NeuralDevice`] contract, frame delivery itself happens on the
    /// hot path via [`FrameSink::on_frame`]: the caller pumps borrowed
    /// [`AcquisitionFrame`]s with [`emit_next`](Self::emit_next) (interleaving its
    /// own work, honouring a [`max_frames`](FileReplayConfig::max_frames) cap),
    /// or delegates the whole recording to [`stream_to`](Self::stream_to) for a
    /// blocking, wall-clock-paced drive. No allocation occurs after `start` — all
    /// payload buffers are sized in [`open`](NeuralDevice::open).
    fn start(&mut self, sink: &dyn FrameSink) -> Result<()> {
        if self.state == State::Started {
            return Err(NsiError::InvalidState("start while started"));
        }
        self.sample_cursor = 0;
        self.seq = 0;
        self.frames_emitted = 0;
        self.start_instant = None;
        self.state = State::Started;
        sink.on_event(&DeviceEvent::Started {
            stream_id: FILE_STREAM_ID,
        });
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if self.state != State::Started {
            return Err(NsiError::InvalidState("stop while not started"));
        }
        self.state = State::Opened;
        Ok(())
    }

    fn stimulate(&mut self, _cmd: &StimulationCommand<'_>) -> Result<StimAck> {
        Err(NsiError::Unsupported("replay device cannot stimulate"))
    }

    fn clock(&self) -> ClockInfo {
        ClockInfo {
            domain_id: FILE_DOMAIN_ID,
            source: ClockSource::DeviceFree,
            nominal_rate_milli_hz: (self.sample_rate_hz * 1000.0).round() as u64,
            est_offset_ns: 0,
            est_drift_ppb: 0,
            uncertainty_ns: SYNC_UNCERTAINTY_EXACT,
        }
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use nsi_store::{OpenEphysWriter, RecordingMeta, WriterSink, ZarrWriter};

    /// Records every frame's header fields + decoded i16 samples and the event
    /// stream, so tests can assert frame count, seq, timestamps, and bit-exact
    /// sample fidelity. Uses a `Mutex` only because this is a test sink — the
    /// hot-path contract is exercised by the production sinks in `nsi-store`.
    #[derive(Default)]
    struct RecordingSink {
        inner: Mutex<Recorded>,
    }

    #[derive(Default)]
    struct Recorded {
        frames: u64,
        total_samples: u64,
        seqs: Vec<u64>,
        device_clock_ts: Vec<u64>,
        t_mono_ns: Vec<u64>,
        /// All decoded i16 samples, in interleaved emit order.
        samples: Vec<i16>,
        events: Vec<DeviceEvent>,
    }

    impl FrameSink for RecordingSink {
        fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
            let h = frame.header();
            let mut r = self.inner.lock().unwrap();
            r.frames += 1;
            r.total_samples += h.n_samples as u64;
            r.seqs.push(h.seq);
            r.device_clock_ts.push(h.device_clock_ts);
            r.t_mono_ns.push(h.t_mono_ns);
            for pair in frame.payload().chunks_exact(2) {
                r.samples.push(i16::from_le_bytes([pair[0], pair[1]]));
            }
        }
        fn on_event(&self, event: &DeviceEvent) {
            self.inner.lock().unwrap().events.push(event.clone());
        }
    }

    /// Builds a recording at `dir` via `make_writer`: `n_ch` channels, `n_samples`
    /// time rows, with deterministic value `sample*scale + channel` per element.
    fn write_recording<W: WriterSink + FrameSink>(
        n_ch: u16,
        n_samples: u32,
        scale: i16,
        make_writer: impl FnOnce() -> W,
    ) {
        let w = make_writer();
        let mut payload = Vec::new();
        for s in 0..n_samples {
            for c in 0..n_ch {
                let v = (s as i16) * scale + c as i16;
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = n_ch;
        h.n_samples = n_samples;
        w.on_frame(&AcquisitionFrame::new(&h, &payload).unwrap());
        w.finish().unwrap();
    }

    fn open_stream(dev: &mut FileReplayDevice, n_ch: u32, chunk: u32) {
        let mut scfg = StreamConfig::default();
        scfg.n_channels = n_ch;
        scfg.dtype = Dtype::I16;
        scfg.chunk_samples = chunk;
        dev.open(&scfg).unwrap();
    }

    fn unique_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "nsi-replay-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ))
    }

    /// `start` + `stream_to` streams the whole recording, with correct frame
    /// count, monotonic seq, coherent timestamps, bit-exact samples, and a
    /// Started event opening the run.
    #[test]
    fn start_streams_whole_zarr_recording() {
        let dir = unique_dir("zarr-start");
        let _ = std::fs::remove_dir_all(&dir);
        let (n_ch, n_sm, scale, sr) = (2u16, 25u32, 3i16, 1000.0);
        write_recording(n_ch, n_sm, scale, || {
            ZarrWriter::create(&dir, RecordingMeta::new(n_ch as u32, sr), 8).unwrap()
        });

        let mut cfg = FileReplayConfig::new(&dir);
        cfg.chunk_samples = 8;
        cfg.speed_milli = 0; // max speed; no wall-clock pacing in the test
        let mut dev = FileReplayDevice::open_recording(cfg).unwrap();
        assert_eq!(dev.n_samples(), n_sm as u64);
        // capabilities() reflects the file.
        assert_eq!(dev.capabilities().max_channels, n_ch as u32);
        assert_eq!(
            dev.capabilities().sample_rates_milli_hz,
            vec![(sr * 1000.0) as u64]
        );

        open_stream(&mut dev, n_ch as u32, 8);
        let sink = RecordingSink::default();
        dev.start(&sink).unwrap();
        let delivered = dev.stream_to(&sink).unwrap(); // drains the whole recording
        dev.stop().unwrap();
        assert_eq!(delivered, 4);

        let r = sink.inner.lock().unwrap();
        // 25 samples / 8 = 4 frames (8,8,8,1).
        assert_eq!(r.frames, 4);
        assert_eq!(r.total_samples, n_sm as u64);
        // Monotonic seq 0..3.
        assert_eq!(r.seqs, vec![0, 1, 2, 3]);
        // device_clock_ts = sample-0 index of each chunk.
        assert_eq!(r.device_clock_ts, vec![0, 8, 16, 24]);
        // t_mono_ns derived from the sample rate (1 kHz → 1 ms/sample).
        assert_eq!(r.t_mono_ns, vec![0, 8_000_000, 16_000_000, 24_000_000]);
        // Bit-exact sample fidelity over the full interleaved stream.
        assert_eq!(r.samples.len(), (n_sm as usize) * (n_ch as usize));
        for s in 0..n_sm as usize {
            for c in 0..n_ch as usize {
                let got = r.samples[s * n_ch as usize + c];
                assert_eq!(got, (s as i16) * scale + c as i16);
            }
        }
        // `start` emitted exactly one Started event for this stream.
        assert_eq!(
            r.events,
            vec![DeviceEvent::Started {
                stream_id: FILE_STREAM_ID
            }]
        );
        drop(r);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The pull model: `start_streaming` + a manual `emit_next` loop, then `stop`.
    #[test]
    fn pull_model_emit_next_loop() {
        let dir = unique_dir("zarr-pull");
        let _ = std::fs::remove_dir_all(&dir);
        write_recording(2, 25, 2, || {
            ZarrWriter::create(&dir, RecordingMeta::new(2, 1000.0), 8).unwrap()
        });

        let mut cfg = FileReplayConfig::new(&dir);
        cfg.chunk_samples = 8;
        cfg.speed_milli = 0;
        let mut dev = FileReplayDevice::open_recording(cfg).unwrap();
        open_stream(&mut dev, 2, 8);

        let sink = RecordingSink::default();
        dev.start(&sink).unwrap();
        let mut delivered = 0;
        while dev.emit_next(&sink).unwrap() {
            delivered += 1;
        }
        dev.stop().unwrap();

        assert_eq!(delivered, 4);
        assert_eq!(dev.frames_emitted(), 4);
        assert_eq!(sink.inner.lock().unwrap().total_samples, 25);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `max_frames` caps delivery — essential for bounding a looping replay.
    #[test]
    fn max_frames_caps_a_looping_replay() {
        let dir = unique_dir("zarr-cap");
        let _ = std::fs::remove_dir_all(&dir);
        write_recording(2, 25, 2, || {
            ZarrWriter::create(&dir, RecordingMeta::new(2, 1000.0), 8).unwrap()
        });

        let mut cfg = FileReplayConfig::new(&dir);
        cfg.chunk_samples = 8;
        cfg.speed_milli = 0;
        cfg.loop_playback = true; // would otherwise never terminate
        cfg.max_frames = 10;
        let mut dev = FileReplayDevice::open_recording(cfg).unwrap();
        open_stream(&mut dev, 2, 8);

        let sink = RecordingSink::default();
        dev.start(&sink).unwrap();
        dev.stream_to(&sink).unwrap(); // terminates thanks to the cap
        dev.stop().unwrap();
        assert_eq!(dev.frames_emitted(), 10);
        let r = sink.inner.lock().unwrap();
        assert_eq!(r.frames, 10);
        // seq is monotonic across the loop wrap.
        assert_eq!(r.seqs, (0..10).collect::<Vec<_>>());
        drop(r);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The same replay contract holds for an Open Ephys binary recording, and
    /// auto-detection picks the right reader.
    #[test]
    fn replays_open_ephys_recording_autodetected() {
        let dir = unique_dir("oe");
        let _ = std::fs::remove_dir_all(&dir);
        let (n_ch, n_sm) = (3u16, 20u32);
        write_recording(n_ch, n_sm, 5, || {
            OpenEphysWriter::create(&dir, RecordingMeta::new(n_ch as u32, 30_000.0)).unwrap()
        });

        // No explicit format: detect() must find structure.oebin.
        assert_eq!(SourceFormat::detect(&dir), Some(SourceFormat::OpenEphys));
        let mut cfg = FileReplayConfig::new(&dir);
        cfg.chunk_samples = 7;
        cfg.speed_milli = 0;
        let mut dev = FileReplayDevice::open_recording(cfg).unwrap();
        assert_eq!(dev.n_samples(), n_sm as u64);
        assert_eq!(dev.capabilities().max_channels, n_ch as u32);

        open_stream(&mut dev, n_ch as u32, 7);
        let sink = RecordingSink::default();
        dev.start(&sink).unwrap();
        dev.stream_to(&sink).unwrap();
        dev.stop().unwrap();

        let r = sink.inner.lock().unwrap();
        // 20 / 7 = 3 frames (7,7,6).
        assert_eq!(r.frames, 3);
        assert_eq!(r.total_samples, n_sm as u64);
        for s in 0..n_sm as usize {
            for c in 0..n_ch as usize {
                assert_eq!(r.samples[s * n_ch as usize + c], (s as i16) * 5 + c as i16);
            }
        }
        drop(r);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Replays a raw SpikeGLX `.bin` + `.meta` through the full device contract,
    /// auto-detected by the `.bin` extension. Asserts the device reflects the
    /// recording's geometry (from the `.meta`) and that frame count, monotonic
    /// seq, coherent `device_clock_ts`/`t_mono_ns`, and bit-exact interleaved
    /// samples all round-trip — the same fidelity the Zarr/Open Ephys paths give.
    #[test]
    fn replays_raw_spikeglx_bin_autodetected() {
        let bin = unique_dir("rawbin").with_extension("bin");
        let meta = bin.with_extension("meta");
        let _ = std::fs::remove_file(&bin);
        let _ = std::fs::remove_file(&meta);

        let (n_ch, n_sm, scale, sr) = (8u32, 50u32, 9i16, 30_000.0);
        // Headerless interleaved LE int16: value(s, c) = s*scale + c.
        let mut bytes = Vec::with_capacity((n_sm as usize) * (n_ch as usize) * 2);
        for s in 0..n_sm {
            for c in 0..n_ch {
                let v = (s as i16).wrapping_mul(scale).wrapping_add(c as i16);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&bin, &bytes).unwrap();
        // A realistic SpikeGLX-style sidecar (extra keys + the imec rate).
        std::fs::write(
            &meta,
            format!(
                "nSavedChans={n_ch}\nimSampRate={sr}\ntypeThis=imec\nfileSizeBytes={}\n",
                bytes.len()
            ),
        )
        .unwrap();

        // Auto-detection picks RawBin from the `.bin` extension.
        assert_eq!(SourceFormat::detect(&bin), Some(SourceFormat::RawBin));

        let mut cfg = FileReplayConfig::new(&bin);
        cfg.chunk_samples = 16;
        cfg.speed_milli = 0; // max speed; no wall-clock pacing in the test
        let mut dev = FileReplayDevice::open_recording(cfg).unwrap();
        assert_eq!(dev.n_samples(), n_sm as u64);
        assert_eq!(dev.capabilities().max_channels, n_ch);
        assert_eq!(
            dev.capabilities().sample_rates_milli_hz,
            vec![(sr * 1000.0) as u64]
        );

        open_stream(&mut dev, n_ch, 16);
        let sink = RecordingSink::default();
        dev.start(&sink).unwrap();
        let delivered = dev.stream_to(&sink).unwrap();
        dev.stop().unwrap();
        // 50 / 16 = 4 frames (16,16,16,2).
        assert_eq!(delivered, 4);

        let r = sink.inner.lock().unwrap();
        assert_eq!(r.frames, 4);
        assert_eq!(r.total_samples, n_sm as u64);
        assert_eq!(r.seqs, vec![0, 1, 2, 3]);
        assert_eq!(r.device_clock_ts, vec![0, 16, 32, 48]);
        assert_eq!(r.samples.len(), (n_sm as usize) * (n_ch as usize));
        for s in 0..n_sm as usize {
            for c in 0..n_ch as usize {
                let got = r.samples[s * n_ch as usize + c];
                assert_eq!(got, (s as i16).wrapping_mul(scale).wrapping_add(c as i16));
            }
        }
        drop(r);
        let _ = std::fs::remove_file(&bin);
        let _ = std::fs::remove_file(&meta);
    }

    /// A raw `.bin` with no sidecar replays when geometry is supplied explicitly
    /// via [`FileReplayConfig::raw_geometry`] (the CLI `--channels`/`--rate`
    /// path).
    #[test]
    fn replays_raw_bin_with_explicit_geometry() {
        let bin = unique_dir("rawbin-explicit").with_extension("bin");
        let _ = std::fs::remove_file(&bin);
        let (n_ch, n_sm) = (4u32, 24u32);
        let mut bytes = Vec::new();
        for s in 0..n_sm {
            for c in 0..n_ch {
                let v = (s as i16) * 4 + c as i16;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&bin, &bytes).unwrap();

        // No `.meta`: detection still routes by extension, but geometry must be
        // supplied or the reader errors.
        assert!(FileReplayDevice::open_recording(FileReplayConfig::new(&bin)).is_err());

        let mut cfg = FileReplayConfig::new(&bin);
        cfg.chunk_samples = 8;
        cfg.speed_milli = 0;
        cfg.raw_geometry = Some(nsi_store::RawGeometry::new(n_ch, 20_000.0));
        let mut dev = FileReplayDevice::open_recording(cfg).unwrap();
        assert_eq!(dev.capabilities().max_channels, n_ch);
        assert_eq!(dev.clock().nominal_rate_milli_hz, 20_000_000);

        open_stream(&mut dev, n_ch, 8);
        let sink = RecordingSink::default();
        dev.start(&sink).unwrap();
        dev.stream_to(&sink).unwrap();
        dev.stop().unwrap();
        let r = sink.inner.lock().unwrap();
        assert_eq!(r.total_samples, n_sm as u64);
        for s in 0..n_sm as usize {
            for c in 0..n_ch as usize {
                assert_eq!(r.samples[s * n_ch as usize + c], (s as i16) * 4 + c as i16);
            }
        }
        drop(r);
        let _ = std::fs::remove_file(&bin);
    }

    /// `open` rejects a config whose channel count or dtype disagrees with the
    /// recording, and `stimulate` is unsupported on a replay device.
    #[test]
    fn rejects_bad_config_and_stim() {
        let dir = unique_dir("reject");
        let _ = std::fs::remove_dir_all(&dir);
        write_recording(2, 8, 1, || {
            ZarrWriter::create(&dir, RecordingMeta::new(2, 1000.0), 8).unwrap()
        });
        let mut dev = FileReplayDevice::open_recording(FileReplayConfig::new(&dir)).unwrap();

        let mut bad = StreamConfig::default();
        bad.n_channels = 4; // recording has 2
        bad.dtype = Dtype::I16;
        assert!(matches!(dev.open(&bad), Err(NsiError::ConfigRejected(_))));

        let mut wrong_dtype = StreamConfig::default();
        wrong_dtype.n_channels = 2;
        wrong_dtype.dtype = Dtype::F32;
        assert!(matches!(
            dev.open(&wrong_dtype),
            Err(NsiError::ConfigRejected(_))
        ));

        let sh = nsi_core::stim::StimulationCommandHeader::zeroed();
        let cmd = StimulationCommand::new(&sh, &[]);
        assert!(matches!(
            dev.stimulate(&cmd),
            Err(NsiError::Unsupported(_))
        ));

        // emit_next before start is an invalid-state error.
        open_stream(&mut dev, 2, 8);
        let sink = RecordingSink::default();
        assert!(matches!(
            dev.emit_next(&sink),
            Err(NsiError::InvalidState(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `detect` returns `None` on a directory that is neither format.
    #[test]
    fn detect_none_on_unknown_dir() {
        let dir = unique_dir("unknown");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(SourceFormat::detect(&dir), None);
        assert!(RecordingSource::open(&dir, None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
