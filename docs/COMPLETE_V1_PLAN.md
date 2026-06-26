# NSI Complete-V1 Contract

This document is the **locked contract** for the four new library crates
(`nsi-dsp`, `nsi-store`, `nsi-driver-file`, `nsi-loop`) and the `nsi-cli`
(`nsid`) binary that complete NSI into an end-to-end, working system. It is
binding: parallel implementers MUST match these public signatures and the
format specs below.

The goal is a COMPLETE, WORKING system — not a scaffold. No `todo!()`,
`unimplemented!()`, or stub is permitted in any runtime code path. The
skeletons committed alongside this document are already fully implemented and
the whole workspace builds + tests green offline.

## Hard constraints (unchanged from v0)

- **std/core ONLY.** No external crates (no serde/hdf5/zarr/ndarray/tokio/…),
  no C libraries, no network. JSON, the Zarr v2 store, the Open Ephys
  container, and all DSP are hand-rolled on `std`. Path-deps on sibling NSI
  crates are allowed.
- **Offline:** `cargo … --offline`.
- **Interoperable I/O:** the storage formats are the real Zarr v2 store layout
  and the Open Ephys "binary" format (specs below), openable by
  zarr-python / SpikeInterface.
- **Idiomatic Rust:** doc comments on public items, `// SAFETY:` on any
  `unsafe` (there is none — all five crates are `#![forbid(unsafe_code)]`),
  unit tests per crate.
- **`nsi-core` / `nsi-runtime` public APIs are LOCKED** — depended on, never
  modified.

---

## 1. Captured `nsi-core` public API surface (verbatim, the contract we build on)

### `version` (`nsi_core::version`)

```rust
pub const HEADER_VERSION_V0: u8 = 0;
pub const CORE_DOMAIN: u16 = 0;
pub const CORE_OPSET_V0: u16 = 0;

pub struct Version { pub domain: u16, pub opset: u16 }
impl Version {
    pub const CORE_V0: Version;
    pub const fn new(domain: u16, opset: u16) -> Self;
    pub const fn is_compatible_with(self, required: Version) -> bool;
}
// Default = CORE_V0; Display; Copy/Eq/Ord/Hash.

pub struct ExtId { pub namespace: String, pub name: String, pub version: Version }
```

### `error` (`nsi_core::error`)

```rust
#[repr(i32)] pub enum NsiStatus {
    Ok = 0, Error = -1, InvalidArgument = -2, Unsupported = -3,
    InvalidState = -4, VersionMismatch = -5, ConfigRejected = -6,
    Overflow = -7, Timeout = -8, Io = -9,
}
impl NsiStatus { pub const fn is_ok(self) -> bool; }

pub enum NsiError {
    InvalidArgument(&'static str),
    Unsupported(&'static str),
    InvalidState(&'static str),
    VersionMismatch { required: Version, offered: Version },
    ConfigRejected(&'static str),
    Overflow,
    Timeout,
    Io(&'static str),
}
impl NsiError { pub const fn status(&self) -> NsiStatus; } // + Display + std::error::Error

pub type Result<T, E = NsiError> = core::result::Result<T, E>;
```

Note: `NsiError` carries only `&'static str` detail — new crates map their own
errors to these variants (mostly `Io(&'static str)` and `ConfigRejected`).

### `frame` (`nsi_core::frame`)

```rust
pub const FRAME_HEADER_SIZE: usize = 64;
pub const SYNC_UNCERTAINTY_UNKNOWN: u32 = 0xFFFF_FFFF;
pub const SYNC_UNCERTAINTY_EXACT: u32 = 0;

#[repr(u8)] pub enum Dtype { I16=0, I32=1, F32=2, U16=3, I8=4 } // #[non_exhaustive]
impl Dtype { pub const fn size(self) -> usize; pub const fn from_u8(v: u8) -> Option<Self>; }

#[repr(u8)] pub enum FrameKind { Acquisition=0x01, StimAck=0x03, StreamMark=0x04 } // #[non_exhaustive]

pub struct FrameFlags(u8); // PLANAR(1<<0), GAP_BEFORE(1<<2), SATURATED(1<<3),
                           // SYNC_DEGRADED(1<<5), BLANKED(1<<6), EMPTY(0)
impl FrameFlags { from_bits/bits/contains/with/is_planar; BitOr/BitOrAssign }

#[repr(C)] pub struct AcquisitionFrameHeader {  // exactly 64 bytes
    pub frame_kind: u8, pub dtype: u8, pub header_version: u8, pub flags: u8,
    pub domain_id: u16, pub n_channels: u16,
    pub device_id: u32, pub stream_id: u32,
    pub seq: u64,
    pub n_samples: u32, pub sync_uncertainty_ns: u32,
    pub device_clock_ts: u64, pub host_recv_ts_ns: u64, pub t_mono_ns: u64,
    pub reserved: u64,
}
impl AcquisitionFrameHeader {
    pub const fn zeroed() -> Self;
    pub const fn kind(&self) -> Option<FrameKind>;
    pub const fn dtype(&self) -> Option<Dtype>;
    pub const fn flags(&self) -> FrameFlags;
    pub fn payload_len(&self) -> Option<usize>; // n_channels*n_samples*dtype.size()
}

pub struct AcquisitionFrame<'a> { /* header + payload, borrowed */ }
impl<'a> AcquisitionFrame<'a> {
    pub fn new(header: &'a AcquisitionFrameHeader, payload: &'a [u8]) -> Result<Self>;
    pub const fn new_unchecked(header, payload) -> Self;
    pub const fn header(&self) -> &AcquisitionFrameHeader;
    pub const fn payload(&self) -> &[u8];
}
```

### `stim` (`nsi_core::stim`)

```rust
pub const STIM_HEADER_SIZE: usize = 40;
pub const N_PULSES_CONTINUOUS: u32 = 0;

#[repr(u8)] pub enum StimCmdKind { ParametricBiphasic=0, ArbitrarySamples=1 } // #[non_exhaustive]
#[repr(u8)] pub enum TargetMode  { ChannelBitmap=0, ChannelList=1, All=2 }    // #[non_exhaustive]
#[repr(u8)] pub enum TimingMode  { Immediate=0, AtDeviceTs=1, AtTMonoNs=2 }   // #[non_exhaustive]

#[repr(C)] pub struct StimulationCommandHeader { // exactly 40 bytes
    pub cmd_kind: u8, pub target_mode: u8, pub timing_mode: u8, pub flags: u8,
    pub domain_id: u16, pub n_targets: u16,
    pub schedule_ts: u64,
    pub amplitude_uA: i32, pub phase_us: u32, pub interphase_us: u32,
    pub period_us: u32, pub n_pulses: u32, pub reserved: u32,
}
impl StimulationCommandHeader { zeroed / cmd_kind / target_mode / timing_mode }

pub struct StimulationCommand<'a> { /* header + trailer, borrowed */ }
impl<'a> StimulationCommand<'a> {
    pub const fn new(header: &'a StimulationCommandHeader, trailer: &'a [u8]) -> Self;
    pub const fn header(&self) -> &StimulationCommandHeader;
    pub const fn trailer(&self) -> &[u8];
}

pub struct StimAck { pub accepted: bool, pub domain_id: u16,
                     pub scheduled_ts: u64, pub uncertainty_ns: u32 }
```

### `clock` (`nsi_core::clock`)

```rust
#[repr(u8)] pub enum ClockSource { HardwareBarcode=0, Ptp=1, HostNtp=2, DeviceFree=3 } // Ord best->worst
pub struct ClockInfo {
    pub domain_id: u16, pub source: ClockSource, pub nominal_rate_milli_hz: u64,
    pub est_offset_ns: i64, pub est_drift_ppb: i64, pub uncertainty_ns: u32,
}
impl ClockInfo { pub fn map_to_common(&self, device_clock_ts: u64) -> u64; } // runtime owns the fit
```

### `device` (`nsi_core::device`) — the driver/consumer contract

```rust
pub trait FrameSink: Sync {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>);   // hot path: no alloc/lock/syscall
    fn on_event(&self, event: &DeviceEvent);
}

pub trait NeuralDevice: Send {
    fn descriptor(&self) -> &DeviceDescriptor;
    fn capabilities(&self) -> &Capabilities;
    fn open(&mut self, cfg: &StreamConfig) -> Result<()>;
    fn start(&mut self, sink: &dyn FrameSink) -> Result<()>;
    fn stop(&mut self) -> Result<()>;
    fn stimulate(&mut self, cmd: &StimulationCommand<'_>) -> Result<StimAck>;
    fn clock(&self) -> ClockInfo;
}

pub enum DeviceEvent { // #[non_exhaustive]
    Started { stream_id: u32 }, Stopped { stream_id: u32 },
    SequenceGap { seq: u64, missed: u64 }, Overflow { dropped: u64 },
    ClockChanged { domain_id: u16, source: ClockSource },
    Error { detail: &'static str },
}

pub struct Position3D { pub x: f32, pub y: f32, pub z: f32 }
pub struct Electrode  { pub contact_id: u32, pub position: Position3D, pub shank: u16, pub well: u16 }
pub struct Geometry   { pub electrodes: Vec<Electrode>, pub channel_map: Vec<u32> } // Default
pub struct DeviceDescriptor { pub device_id: u32, pub vendor: String, pub model: String,
    pub serial: String, pub version: Version, pub geometry: Geometry }

pub struct StimCaps { pub max_targets: u32, pub max_amplitude_uA: i32,
    pub arbitrary: bool, pub latency_bound_ns: u64 }
pub struct Features(u64); // PLANAR_LAYOUT(1<<0), HARDWARE_SYNC(1<<1), BACKPRESSURE(1<<2), EMPTY(0)
pub struct Capabilities {
    pub core_version: Version, pub max_channels: u32,
    pub sample_rates_milli_hz: Vec<u64>, pub dtypes: Vec<Dtype>,
    pub stim: Option<StimCaps>, pub clock_sources: Vec<ClockSource>,
    pub features: Features, pub extensions: Vec<ExtId>,
}

pub enum OverflowPolicy { DropWithGap, BackPressure } // #[non_exhaustive]
pub struct StreamConfig {
    pub version: Version, pub n_channels: u32, pub sample_rate_milli_hz: u64,
    pub dtype: Dtype, pub planar: bool, pub clock_source: Option<ClockSource>,
    pub overflow_policy: OverflowPolicy, pub chunk_samples: u32,
} // Default: CORE_V0, i16, DropWithGap, zeros
```

### `nsi-runtime` (skimmed; available for wiring, not required by the new libs)

```rust
pub const CACHE_LINE: usize = 64;
pub use clock::{ClockService, DomainModel};
pub use dispatch::FanOut;
pub use pool::{Loan, MessagePool, PoolError};
pub use ring::{spsc, RingConsumer, RingProducer};
pub use table::{DeviceEntry, DeviceTable, Probe};
```

`nsi-driver-emu` provides `SyntheticDevice` (real `NeuralDevice`,
`emit_chunk(&sink)` step function), `SyntheticConfig`, `WaveformParams`, and a
`ReplayDevice` stub (superseded by `nsi-driver-file`).

---

## 2. New-crate public APIs (the contract)

### 2.1 `nsi-dsp` — real-time DSP over acquisition chunks

Depends on `nsi-core`. `#![forbid(unsafe_code)]`. Allocation-free per chunk
after sizing. Works on a **channel-major `f32`** decode of each frame.

```rust
// buffer.rs
pub struct ChunkBuffer { /* channel-major f32, data[c*n_samples + s] */ }
impl ChunkBuffer {
    pub fn with_capacity(n_channels: usize, n_samples: usize) -> Self;
    pub fn n_channels(&self) -> usize;
    pub fn n_samples(&self) -> usize;
    pub fn as_slice(&self) -> &[f32];
    pub fn as_mut_slice(&mut self) -> &mut [f32];
    pub fn channel(&self, ch: usize) -> &[f32];
    pub fn channel_mut(&mut self, ch: usize) -> &mut [f32];
    pub fn load_frame(&mut self, frame: &AcquisitionFrame<'_>) -> Result<()>; // any dtype/layout
    pub fn resize(&mut self, n_channels: usize, n_samples: usize);
}

// filter.rs  — Direct-Form-II-Transposed biquad, per-channel state
pub struct BiquadCoeffs { pub b0: f32, pub b1: f32, pub b2: f32, pub a1: f32, pub a2: f32 }
impl BiquadCoeffs {
    pub const IDENTITY: BiquadCoeffs;
    pub fn bandpass(f0: f64, q: f64, fs: f64) -> Self;   // RBJ cookbook, 0 dB peak
}
pub struct Biquad { /* coeffs + z1,z2 */ }
impl Biquad {
    pub fn new(coeffs: BiquadCoeffs) -> Self;
    pub fn reset(&mut self);
    pub fn process_sample(&mut self, x: f32) -> f32;
    pub fn process_in_place(&mut self, buf: &mut [f32]);
}
pub struct BandpassFilter { /* per-channel bank */ }
impl BandpassFilter {
    pub fn new(n_channels: usize, low_hz: f64, high_hz: f64, fs: f64) -> Self;
    pub fn design(low_hz: f64, high_hz: f64, fs: f64) -> BiquadCoeffs;
    pub fn n_channels(&self) -> usize;
    pub fn reset(&mut self);
    pub fn process_chunk(&mut self, data: &mut [f32], n_channels: usize, n_samples: usize);
}

// car.rs  — common-average reference
pub struct CommonAverageReference;
impl CommonAverageReference {
    pub fn new() -> Self;
    pub fn process_chunk(&self, data: &mut [f32], n_channels: usize, n_samples: usize);
}

// detect.rs  — per-channel MAD/std threshold + refractory, peak-amplitude feature
pub enum ThresholdMode { Mad, Std }
pub struct SpikeDetectorConfig {
    pub k: f32, pub mode: ThresholdMode, pub refractory_samples: u32,
    pub negative: bool, pub calibration_samples: u32,
} // Default: k=4.5, Mad, refractory=30, negative=true, calib=30000
pub struct Feature { pub peak_amplitude: f32 }
pub struct SpikeEvent { pub channel: u32, pub sample_index: u64,
                        pub t_mono_ns: u64, pub feature: Feature }
pub struct SpikeDetector { /* per-channel running noise + refractory + cursor */ }
impl SpikeDetector {
    pub fn new(n_channels: usize, config: SpikeDetectorConfig) -> Self;
    pub fn config(&self) -> &SpikeDetectorConfig;
    pub fn sample_cursor(&self) -> u64;
    pub fn reset(&mut self);
    pub fn process_chunk(&mut self, data: &[f32], n_channels: usize, n_samples: usize,
                         chunk_t_mono_ns: u64, sample_period_ns: u64,
                         out: &mut Vec<SpikeEvent>);
}

// pipeline.rs  — decode -> bandpass -> CAR -> detect
pub struct PipelineConfig {
    pub n_channels: usize, pub sample_rate_hz: f64,
    pub low_hz: f64, pub high_hz: f64, pub apply_car: bool,
    pub detector: SpikeDetectorConfig,
}
impl PipelineConfig { pub fn extracellular(n_channels: usize, sample_rate_hz: f64) -> Self; }
pub struct Pipeline { /* buffer + filter + car + detector */ }
impl Pipeline {
    pub fn new(config: PipelineConfig) -> Self;
    pub fn config(&self) -> &PipelineConfig;
    pub fn working_buffer(&self) -> &ChunkBuffer;
    pub fn reset(&mut self);
    pub fn process_frame(&mut self, frame: &AcquisitionFrame<'_>, out: &mut Vec<SpikeEvent>) -> Result<usize>;
}
```

Re-exports: `ChunkBuffer, CommonAverageReference, Feature, SpikeDetector,
SpikeDetectorConfig, SpikeEvent, ThresholdMode, BandpassFilter, Biquad,
BiquadCoeffs, Pipeline, PipelineConfig`.

### 2.2 `nsi-store` — at-rest storage (writers + readers)

Depends on `nsi-core`. On-disk dtype is **`int16` little-endian**, layout
**interleaved / sample-major**, for both formats.

```rust
// sink.rs
pub trait WriterSink: FrameSink {     // FrameSink + finishable
    fn finish(&self) -> Result<()>;   // idempotent; flush + finalise metadata
    fn samples_written(&self) -> u64;
}

// meta.rs
pub struct RecordingMeta {
    pub n_channels: u32, pub sample_rate_hz: f64, pub device_id: u32,
    pub domain_id: u16, pub channel_names: Vec<String>, pub bit_volts: f64,
}
impl RecordingMeta {
    pub fn new(n_channels: u32, sample_rate_hz: f64) -> Self;
    pub fn from_descriptor(desc: &DeviceDescriptor, n_channels: u32, sample_rate_hz: f64) -> Self;
}

// json.rs  — tiny hand-rolled JSON value/writer/parser
pub enum Json { Null, Bool(bool), Int(i64), Float(f64), Str(String),
                Array(Vec<Json>), Object(BTreeMap<String, Json>) }
impl Json { to_string / get / as_i64 / as_f64 / as_str / as_array / parse }
pub fn object(entries: impl IntoIterator<Item = (&'static str, Json)>) -> Json;

// zarr.rs
pub struct ZarrWriter { /* Mutex<state>, root, meta, chunk_samples */ }
impl ZarrWriter {
    pub fn create(root: impl AsRef<Path>, meta: RecordingMeta, chunk_samples: usize) -> Result<Self>;
    pub fn root(&self) -> &Path;
} // impl FrameSink + WriterSink
pub struct ZarrReader { /* parsed .zarray/.zattrs */ }
impl ZarrReader {
    pub fn open(root: impl AsRef<Path>) -> Result<Self>;
    pub fn n_samples(&self) -> u64;
    pub fn n_channels(&self) -> u32;
    pub fn sample_rate_hz(&self) -> f64;
    pub fn read_interleaved(&self, start: u64, count: usize) -> Result<Vec<i16>>;
}

// openephys.rs
pub struct OpenEphysWriter { /* Mutex<BufWriter>, root, meta */ }
impl OpenEphysWriter {
    pub fn create(root: impl AsRef<Path>, meta: RecordingMeta) -> Result<Self>;
    pub fn root(&self) -> &Path;
} // impl FrameSink + WriterSink
pub struct OpenEphysReader { /* parsed structure.oebin */ }
impl OpenEphysReader {
    pub fn open(root: impl AsRef<Path>) -> Result<Self>;
    pub fn n_samples(&self) -> u64;
    pub fn n_channels(&self) -> u32;
    pub fn sample_rate_hz(&self) -> f64;
    pub fn read_interleaved(&self, start: u64, count: usize) -> Result<Vec<i16>>;
}
```

Re-exports: `RecordingMeta, OpenEphysReader, OpenEphysWriter, WriterSink,
ZarrReader, ZarrWriter`. Each writer round-trips through its matching reader
(unit-tested).

### 2.3 `nsi-driver-file` — replay a recording as a live device

Depends on `nsi-core` + `nsi-store`. Implements `NeuralDevice`.

```rust
// source.rs
pub enum SourceFormat { Zarr, OpenEphys }
impl SourceFormat { pub fn detect(root: &Path) -> Option<SourceFormat>; }
pub struct RecordingSource { /* enum over ZarrReader|OpenEphysReader */ }
impl RecordingSource {
    pub fn open(root: impl AsRef<Path>, format: Option<SourceFormat>) -> Result<Self>;
    pub fn root(&self) -> &Path;
    pub fn n_samples(&self) -> u64;
    pub fn n_channels(&self) -> u32;
    pub fn sample_rate_hz(&self) -> f64;
    pub fn read_interleaved(&self, start: u64, count: usize) -> Result<Vec<i16>>;
}

// device.rs
pub struct FileReplayConfig {
    pub path: PathBuf, pub format: Option<SourceFormat>, pub chunk_samples: u32,
    pub speed_milli: u64, pub loop_playback: bool, pub device_id: u32,
}
impl FileReplayConfig { pub fn new(path: impl Into<PathBuf>) -> Self; } // realtime, non-looping
pub struct FileReplayDevice { /* source + descriptor/caps + reusable header/payload + cursors */ }
impl FileReplayDevice {
    pub fn open_recording(config: FileReplayConfig) -> Result<Self>; // reads metadata
    pub fn n_samples(&self) -> u64;
    pub fn emit_next(&mut self, sink: &dyn FrameSink) -> Result<bool>; // paced; false at EOF
}
// impl NeuralDevice: open validates n_channels==recording, dtype==i16; start emits Started;
// stimulate -> Unsupported; clock -> DeviceFree at the recording rate.
// emit_next stamps monotonic seq, device_clock_ts = sample index, t_mono_ns from rate,
// and (when speed_milli != 0) sleeps to pace to wall-clock * (1000/speed_milli).
```

Re-exports: `FileReplayConfig, FileReplayDevice, RecordingSource, SourceFormat`.

### 2.4 `nsi-loop` — closed-loop controller with latency stats

Depends on `nsi-core` + `nsi-dsp`.

```rust
// latency.rs
pub struct LatencyStats { pub count: u64, pub min_ns: u64, pub max_ns: u64,
                          pub mean_ns: u64, pub p99_ns: u64 }
impl LatencyStats { pub const EMPTY: LatencyStats; }
pub struct LatencyTracker { /* exact min/max/sum/count + bounded reservoir for p99 */ }
impl LatencyTracker {
    pub fn with_capacity(capacity: usize) -> Self;
    pub fn record(&mut self, ns: u64);
    pub fn count(&self) -> u64;
    pub fn stats(&self) -> LatencyStats;     // nearest-rank p99 over reservoir
}

// trigger.rs
pub enum TriggerPolicy { EverySpike, OnChannel(u32), AmplitudeAtLeast(f32), SpikeCount(u32) }
impl TriggerPolicy { pub fn fires(&self, event: &SpikeEvent, accumulated: u32) -> bool; }

// controller.rs
pub struct StimTemplate { pub amplitude_uA: i32, pub phase_us: u32,
    pub interphase_us: u32, pub period_us: u32, pub n_pulses: u32 } // Default biphasic
pub struct ClosedLoopConfig { pub trigger: TriggerPolicy, pub template: StimTemplate,
    pub refractory_ns: u64, pub latency_capacity: usize }            // Default
pub struct ClosedLoop { /* tracker + trigger state + counters */ }
impl ClosedLoop {
    pub fn new(config: ClosedLoopConfig) -> Self;
    pub fn fired(&self) -> u64;
    pub fn accepted(&self) -> u64;
    pub fn latency(&self) -> LatencyStats;
    pub fn on_spikes(&mut self, events: &[SpikeEvent], device: &mut dyn NeuralDevice) -> Result<u64>;
    pub fn on_spike(&mut self, event: &SpikeEvent, device: &mut dyn NeuralDevice) -> Result<bool>;
    // builds a ParametricBiphasic / TargetMode::All / TimingMode::Immediate command;
    // times the stimulate() round-trip with Instant; records ns; honours refractory_ns.
}
```

Re-exports: `ClosedLoop, ClosedLoopConfig, StimTemplate, LatencyStats,
LatencyTracker, TriggerPolicy`.

### 2.5 `nsi-cli` (`nsid`) — end-to-end binary

Depends on all NSI crates by path. `lib` name `nsi_cli`, bin name `nsid`.

```rust
pub fn run(argv: &[String], out: &mut dyn Write) -> i32;   // exit code
pub enum Command { Help, Record(RecordArgs), Replay(ReplayArgs),
                   Process(ProcessArgs), Loop(LoopArgs), Info(InfoArgs) }
pub struct Args { pub command: Command }
impl Args { pub fn parse(argv: &[String]) -> Result<Args, String>; }
// cmd::{record,replay,process,loop_cmd,info}::run(&Args, &mut dyn Write) -> Result<(), String>
```

---

## 3. Storage format specs (implemented in full)

### 3.1 Zarr v2 store layout (`ZarrWriter` / `ZarrReader`)

Directory tree under `<root>/`:

```
<root>/.zgroup                {"zarr_format":2}
<root>/.zattrs                {"nsi_format":"nsi-zarr-v1"}
<root>/traces/.zarray         array metadata (see below)
<root>/traces/.zattrs         {"sample_rate":F, "gain_to_uV":F, "channel_names":[...]}
<root>/traces/<i>.0           raw little-endian int16 chunk files, i = 0,1,2,...
```

`traces/.zarray` (compact JSON, keys emitted sorted):

```json
{"chunks":[C,N],"compressor":null,"dtype":"<i2","fill_value":0,
 "filters":null,"order":"C","shape":[T,N],"zarr_format":2}
```

- `shape = [T, N]`: `T` = total samples-per-channel (time), `N` = channels.
- `chunks = [C, N]`: time-chunked by `C = chunk_samples`, full channel width.
- `dtype = "<i2"` (little-endian int16), `order = "C"` (row-major: time-major,
  so each row is `N` interleaved channel samples), `compressor = null`,
  `filters = null`, `fill_value = 0`.
- Chunk file `i.0` holds time-rows `[i*C, (i+1)*C)`, **zero-padded** to a full
  `C*N` chunk (Zarr v2 requires full-size chunks; the partial final chunk is
  padded). Bytes are `C*N` little-endian int16 in C order
  (`row0: ch0..chN-1, row1: ...`).

This is exactly what `zarr.open(root)["traces"]` (zarr-python) and
SpikeInterface's `read_zarr` read; `sample_rate` / `channel_names` /
`gain_to_uV` live in `traces/.zattrs`.

### 3.2 Open Ephys "binary" format (`OpenEphysWriter` / `OpenEphysReader`)

Directory tree under `<root>/`:

```
<root>/structure.oebin                          JSON manifest
<root>/continuous/NSI-100.0/continuous.dat      headerless interleaved int16
```

`continuous.dat`: a flat little-endian int16 stream, interleaved sample-major:
`[s0c0, s0c1, …, s0c(N-1), s1c0, …]`. No header, no padding. Total length =
`T * N * 2` bytes.

`structure.oebin` (compact JSON):

```json
{"GUI version":"nsi-store-1.0",
 "continuous":[{"folder_name":"NSI-100.0/","sample_rate":F,"num_channels":N,
                "num_samples":T,"source_processor_name":"NSI",
                "source_processor_id":100,"stream_name":"NSI",
                "channels":[{"channel_name":"CH1","bit_volts":B,"units":"uV"}, ...]}],
 "events":[],"spikes":[]}
```

This is the schema SpikeInterface's `read_openephys(folder, stream_name=...)`
expects for a single continuous stream. The reader trusts `num_samples` when
non-zero, else falls back to `file_size / (2*N)` (so a recording opened
mid-write is still readable).

---

## 4. `nsid` CLI command topology (implemented)

```
nsid record  --out <dir> [--device emu|file] [--input <path>]
             [--format zarr|openephys] [--channels N] [--rate HZ]
             [--chunk N] [--frames N] [--speed X]
    emu : SyntheticDevice -> WriterSink (writes a store).
    file: FileReplayDevice(--input) -> WriterSink (transcodes between formats).

nsid replay  --input <dir> [--format zarr|openephys] [--speed X] [--loop]
    FileReplayDevice -> counting sink; reports frames/samples + wall time.

nsid process --input <dir> [--low HZ] [--high HZ] [--no-car] [--k F]
    RecordingSource -> nsi-dsp Pipeline; reports total spikes detected.

nsid loop    --input <dir> [--low HZ] [--high HZ] [--amp uA] [--channel C] [--k F]
    RecordingSource -> Pipeline -> ClosedLoop -> stim-capable SyntheticDevice;
    reports stims issued/accepted and round-trip latency min/mean/p99/max.

nsid info    --input <dir>
    RecordingSource metadata: format, channels, sample_rate, samples, duration.

nsid help
```

Argument parsing is hand-rolled (`--key value`, bare `--flag`); unknown
commands/options and missing required options return exit code 2 with usage.

---

## 5. Status

- Workspace `Cargo.toml` updated: members now include `nsi-dsp`, `nsi-store`,
  `nsi-driver-file`, `nsi-loop`, `nsi-cli`.
- `cargo build --workspace --offline`: **green** (no errors; the only
  warnings are a pre-existing `nsi-conformance` dead-code warning).
- `cargo test` for the five new crates: **green** (DSP filter/CAR/detector,
  store JSON + Zarr/Open Ephys round-trips, file-replay of a Zarr recording,
  loop latency + trigger, CLI arg parsing).
- End-to-end `nsid` smoke test verified: `record` (emu→Zarr) → `info` →
  `process` → `loop`, plus `record --device file` transcoding Zarr→Open Ephys;
  the emitted Zarr `.zarray` matches the spec above.
- All five crates are `#![forbid(unsafe_code)]`; no `todo!()`/`unimplemented!()`
  in any runtime path.
```
