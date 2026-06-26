//! Hand-rolled argument parsing for `nsid` (no external CLI crate).

use std::path::PathBuf;

/// Top-level usage text.
pub const USAGE: &str = "\
nsid — NSI command-line tool

USAGE:
  nsid run     --source emu|file[:PATH] --rate HZ --channels N
               --pipeline filter,car,detect --sink zarr:PATH|oebin:PATH
               [--chunk N] [--frames N] [--low HZ] [--high HZ] [--k F]
               [--amp uA] [--closed-loop]
  nsid demo    [--out <dir>] [--channels N] [--rate HZ] [--frames N]
  nsid record  --out <dir> [--device emu|file] [--input <path>]
               [--source intan:HOST:CMDPORT[:DATAPORT]]
               [--format zarr|openephys] [--channels N] [--rate HZ]
               [--chunk N] [--frames N] [--speed X]
  nsid replay  --input <dir> [--format zarr|openephys] [--speed X] [--loop]
  nsid process --input <dir>|--source intan:HOST:CMDPORT[:DATAPORT]
               [--channels N] [--rate HZ] [--frames N]
               [--low HZ] [--high HZ] [--no-car] [--k F]
  nsid sort    --source emu|file:PATH|bin:PATH.bin|intan:HOST:CMDPORT[:DATAPORT]
               --out sorting.npz [--rate HZ] [--channels N] [--frames N]
               [--low HZ] [--high HZ] [--no-car] [--k F]
               [--threshold F] [--max-units N] [--batch]
  nsid monitor --source emu|file:PATH|bin:PATH.bin|intan:HOST:CMDPORT[:DATAPORT]
               [--rate HZ] [--channels N] [--port PORT] [--chunk N]
               [--frames N] [--duration SECS] [--low HZ] [--high HZ]
               [--no-car] [--k F] [--sort] [--no-open]
               (bin:PATH replays a raw SpikeGLX/Neuropixels int16 .bin; geometry
               comes from a same-stem .meta, else pass --channels N --rate HZ)
  nsid intan-selftest [--channels N] [--rate HZ] [--blocks N] [--out <dir>]
  nsid loop    --input <dir> [--low HZ] [--high HZ] [--amp uA]
               [--channel C] [--k F]
  nsid info    --input <dir>
  nsid help";

/// Which storage format to read/write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Zarr v2 store.
    Zarr,
    /// Open Ephys binary.
    OpenEphys,
}

/// The source device for `record`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    /// The synthetic emulator generator.
    Emu,
    /// Replay an existing recording (requires `--input`).
    File,
    /// A live Intan RHX device over TCP (requires `--source intan:...`).
    Intan,
}

/// Connection parameters parsed from an `intan:HOST:CMDPORT[:DATAPORT]` spec.
/// `DATAPORT` defaults to `CMDPORT + 1` (RHX's `5000`/`5001` convention).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntanSpec {
    /// RHX host (the machine running the acquisition software).
    pub host: String,
    /// RHX text command port.
    pub command_port: u16,
    /// RHX binary waveform-data port.
    pub data_port: u16,
}

/// The data source for `run`: the synthetic emulator, a file replay, a raw
/// SpikeGLX `.bin`, or a live Intan RHX device over TCP.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceSpec {
    /// Synthesize live frames with the emulator.
    Emu,
    /// Replay an existing recording (Zarr / Open Ephys directory, or a raw
    /// `.bin`/`.dat` auto-detected by extension) at `PATH`.
    File(PathBuf),
    /// Replay a raw interleaved `int16` `.bin` (SpikeGLX / Neuropixels). Geometry
    /// comes from a same-stem `.meta`/`.json` sidecar, or — when absent — from the
    /// explicit `channels`/`rate` (CLI `--channels`/`--rate`).
    RawBin {
        /// Path to the `.bin`/`.dat` file.
        path: PathBuf,
        /// Explicit channel count, or `None` to take it from a sidecar.
        channels: Option<u32>,
        /// Explicit sample rate (Hz), or `None` to take it from a sidecar.
        rate: Option<f64>,
    },
    /// Connect to a live Intan RHX device over TCP.
    Intan(IntanSpec),
}

/// The storage sink for `run`: a Zarr store or an Open Ephys directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SinkSpec {
    /// Output format.
    pub format: Format,
    /// Output directory.
    pub path: PathBuf,
}

/// Which DSP stages the `run` pipeline applies, parsed from a comma list such
/// as `filter,car,detect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineStages {
    /// Apply the band-pass filter.
    pub filter: bool,
    /// Apply common-average reference.
    pub car: bool,
    /// Run spike detection (required for closed loop).
    pub detect: bool,
}

/// Parsed `run` options: the unified source -> runtime -> DSP -> sink pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct RunArgs {
    /// Where frames come from.
    pub source: SourceSpec,
    /// Where processed samples are written.
    pub sink: SinkSpec,
    /// Which DSP stages to apply.
    pub stages: PipelineStages,
    /// Channel count (emulator) / expected channel count.
    pub channels: u32,
    /// Sample rate, hertz.
    pub rate_hz: f64,
    /// Samples-per-channel per frame.
    pub chunk: u32,
    /// Number of frames (emulator); `0` = until file exhausted.
    pub frames: u64,
    /// Band-pass low edge (Hz).
    pub low_hz: f64,
    /// Band-pass high edge (Hz).
    pub high_hz: f64,
    /// Threshold multiplier `k`.
    pub k: f32,
    /// Stim amplitude, microamps (closed loop).
    pub amp_ua: i32,
    /// Run the closed-loop controller on detected spikes.
    pub closed_loop: bool,
}

/// Parsed `demo` options: a self-contained end-to-end proof.
#[derive(Debug, Clone, PartialEq)]
pub struct DemoArgs {
    /// Working directory for the demo's stores (a temp dir if `None`).
    pub out: Option<PathBuf>,
    /// Channel count to synthesize.
    pub channels: u32,
    /// Sample rate, hertz.
    pub rate_hz: f64,
    /// Number of frames to synthesize.
    pub frames: u64,
}

/// Parsed `record` options.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordArgs {
    /// Output store directory.
    pub out: PathBuf,
    /// Source device.
    pub device: DeviceKind,
    /// Input recording (for `--device file`).
    pub input: Option<PathBuf>,
    /// Live Intan RHX connection (set when `--source intan:...` is given).
    pub intan: Option<IntanSpec>,
    /// Output format.
    pub format: Format,
    /// Channel count (emulator).
    pub channels: u32,
    /// Sample rate, hertz (emulator).
    pub rate_hz: f64,
    /// Samples-per-channel per frame.
    pub chunk: u32,
    /// Number of frames to record (emulator); `0` = until file exhausted.
    pub frames: u64,
    /// Replay speed multiplier (file device).
    pub speed: f64,
}

/// Parsed `replay` options.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayArgs {
    /// Input recording directory.
    pub input: PathBuf,
    /// Forced format, or auto-detect.
    pub format: Option<Format>,
    /// Speed multiplier (`0` = max).
    pub speed: f64,
    /// Loop at end-of-recording.
    pub loop_playback: bool,
}

/// Where `process` reads its samples from: an at-rest recording or a live
/// Intan RHX device over TCP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessSource {
    /// Read an at-rest recording directory.
    Recording(PathBuf),
    /// Stream from a live Intan RHX device over TCP.
    Intan(IntanSpec),
}

/// Parsed `process` options.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessArgs {
    /// Where samples come from.
    pub source: ProcessSource,
    /// Channel count (Intan source).
    pub channels: u32,
    /// Sample rate, hertz (Intan source).
    pub rate_hz: f64,
    /// Number of blocks/frames to pull from a live Intan source (`0` = until EOF).
    pub frames: u64,
    /// Band-pass low edge (Hz).
    pub low_hz: f64,
    /// Band-pass high edge (Hz).
    pub high_hz: f64,
    /// Apply common-average reference.
    pub car: bool,
    /// Threshold multiplier `k`.
    pub k: f32,
}

/// Parsed `sort` options: source -> DSP(detect) -> nsi-sort -> npz.
#[derive(Debug, Clone, PartialEq)]
pub struct SortArgs {
    /// Where frames come from (`emu`, `file:PATH`, or `intan:...`).
    pub source: SourceSpec,
    /// Output path for the SpikeInterface-readable `.npz` (a `.json` sidecar is
    /// written next to it).
    pub out: PathBuf,
    /// Channel count (emulator / Intan source).
    pub channels: u32,
    /// Sample rate, hertz (emulator / Intan source).
    pub rate_hz: f64,
    /// Number of frames to synthesize/pull (emulator/Intan); `0` = until EOF.
    pub frames: u64,
    /// Band-pass low edge (Hz).
    pub low_hz: f64,
    /// Band-pass high edge (Hz).
    pub high_hz: f64,
    /// Apply common-average reference.
    pub car: bool,
    /// Threshold multiplier `k` for detection.
    pub k: f32,
    /// Cosine-similarity acceptance threshold for the matcher.
    pub threshold: f32,
    /// Maximum number of units.
    pub max_units: u32,
    /// Use the two-pass batch sorter (higher quality) instead of streaming.
    pub batch: bool,
}

/// Parsed `loop` options.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopArgs {
    /// Input recording directory.
    pub input: PathBuf,
    /// Band-pass low edge (Hz).
    pub low_hz: f64,
    /// Band-pass high edge (Hz).
    pub high_hz: f64,
    /// Stim amplitude, microamps.
    pub amp_ua: i32,
    /// Trigger only on this channel, or `None` for every spike.
    pub channel: Option<u32>,
    /// Threshold multiplier `k`.
    pub k: f32,
}

/// Parsed `monitor` options: source -> DSP -> live monitoring dashboard.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorArgs {
    /// Where frames come from (`emu`, `file:PATH`, or `intan:...`).
    pub source: SourceSpec,
    /// Channel count (emulator / Intan source).
    pub channels: u32,
    /// Sample rate, hertz (emulator / Intan source).
    pub rate_hz: f64,
    /// Samples-per-channel per frame (emulator).
    pub chunk: u32,
    /// Number of frames to synthesize/pull (emulator/Intan); `0` = unbounded.
    pub frames: u64,
    /// Optional run duration in seconds (`0` = until interrupted/exhausted).
    pub duration_s: f64,
    /// TCP port for the dashboard HTTP server (`0` = pick a free port).
    pub port: u16,
    /// Band-pass low edge (Hz).
    pub low_hz: f64,
    /// Band-pass high edge (Hz).
    pub high_hz: f64,
    /// Apply common-average reference.
    pub car: bool,
    /// Threshold multiplier `k` for detection.
    pub k: f32,
    /// Run the spike sorter and surface the unit count + raster unit ids.
    pub sort: bool,
    /// Suppress the (no-op, std-only) browser-open hint.
    pub no_open: bool,
}

/// Parsed `info` options.
#[derive(Debug, Clone, PartialEq)]
pub struct InfoArgs {
    /// Input recording directory.
    pub input: PathBuf,
}

/// Parsed `intan-selftest` options: a hardware-free end-to-end proof of the real
/// Intan RHX driver path against the in-process mock RHX server.
#[derive(Debug, Clone, PartialEq)]
pub struct IntanSelftestArgs {
    /// Working directory for the output Zarr store (a temp dir if `None`).
    pub out: Option<PathBuf>,
    /// Number of amplifier channels the mock streams / the driver enables.
    pub channels: u32,
    /// Sample rate advertised by the mock and confirmed by the driver, hertz.
    pub rate_hz: f64,
    /// Number of waveform data blocks the mock streams before closing.
    pub blocks: u64,
}

/// A parsed top-level command.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Print usage.
    Help,
    /// Wire source -> runtime -> DSP -> sink (with optional closed loop).
    Run(RunArgs),
    /// Self-contained end-to-end demonstration.
    Demo(DemoArgs),
    /// Record a device to a store.
    Record(RecordArgs),
    /// Replay a recording (timing only; no output).
    Replay(ReplayArgs),
    /// Run the DSP pipeline over a recording, reporting spike counts.
    Process(ProcessArgs),
    /// Sort detected spikes into units and write a SpikeInterface-readable npz.
    Sort(SortArgs),
    /// Drive a closed loop over a recording, reporting latency.
    Loop(LoopArgs),
    /// Print recording metadata.
    Info(InfoArgs),
    /// Run a live monitoring dashboard over a source -> DSP pipeline.
    Monitor(MonitorArgs),
    /// Hardware-free end-to-end proof of the Intan RHX driver path (mock server
    /// -> driver -> DSP -> Zarr -> read-back).
    IntanSelftest(IntanSelftestArgs),
}

/// The fully parsed argument set.
#[derive(Debug, Clone, PartialEq)]
pub struct Args {
    /// The selected command.
    pub command: Command,
}

impl Args {
    /// Parses `argv` (excluding the program name).
    pub fn parse(argv: &[String]) -> Result<Args, String> {
        let mut it = argv.iter();
        let sub = match it.next() {
            Some(s) => s.as_str(),
            None => return Ok(Args { command: Command::Help }),
        };
        let rest: Vec<String> = it.cloned().collect();
        let opts = Opts::parse(&rest)?;
        let command = match sub {
            "help" | "-h" | "--help" => Command::Help,
            "run" => Command::Run(parse_run(&opts)?),
            "demo" => Command::Demo(parse_demo(&opts)?),
            "record" => Command::Record(parse_record(&opts)?),
            "replay" => Command::Replay(parse_replay(&opts)?),
            "process" => Command::Process(parse_process(&opts)?),
            "sort" => Command::Sort(parse_sort(&opts)?),
            "loop" => Command::Loop(parse_loop(&opts)?),
            "info" => Command::Info(parse_info(&opts)?),
            "monitor" => Command::Monitor(parse_monitor(&opts)?),
            "intan-selftest" => Command::IntanSelftest(parse_intan_selftest(&opts)?),
            other => return Err(format!("unknown command '{other}'")),
        };
        Ok(Args { command })
    }
}

/// A flat option bag: `--key value` and bare `--flag` (value = "true").
struct Opts {
    map: std::collections::BTreeMap<String, String>,
}

impl Opts {
    fn parse(args: &[String]) -> Result<Opts, String> {
        let mut map = std::collections::BTreeMap::new();
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            let key = a
                .strip_prefix("--")
                .ok_or_else(|| format!("expected --option, got '{a}'"))?;
            // Boolean flags take no value.
            if matches!(
                key,
                "loop" | "car" | "no-car" | "every" | "closed-loop" | "batch" | "sort" | "no-open"
            ) {
                map.insert(key.to_string(), "true".to_string());
                i += 1;
                continue;
            }
            let value = args
                .get(i + 1)
                .ok_or_else(|| format!("--{key} requires a value"))?;
            map.insert(key.to_string(), value.clone());
            i += 2;
        }
        Ok(Opts { map })
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.map.get(key).map(|s| s.as_str())
    }

    fn required(&self, key: &str) -> Result<&str, String> {
        self.get(key).ok_or_else(|| format!("--{key} is required"))
    }

    fn flag(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    fn parse_f64(&self, key: &str, default: f64) -> Result<f64, String> {
        match self.get(key) {
            Some(v) => v.parse().map_err(|_| format!("--{key} must be a number")),
            None => Ok(default),
        }
    }

    fn parse_u64(&self, key: &str, default: u64) -> Result<u64, String> {
        match self.get(key) {
            Some(v) => v.parse().map_err(|_| format!("--{key} must be an integer")),
            None => Ok(default),
        }
    }

    fn parse_u32(&self, key: &str, default: u32) -> Result<u32, String> {
        Ok(self.parse_u64(key, default as u64)? as u32)
    }

    fn parse_i32(&self, key: &str, default: i32) -> Result<i32, String> {
        match self.get(key) {
            Some(v) => v.parse().map_err(|_| format!("--{key} must be an integer")),
            None => Ok(default),
        }
    }
}

fn parse_format(opts: &Opts, default: Format) -> Result<Format, String> {
    match opts.get("format") {
        Some("zarr") => Ok(Format::Zarr),
        Some("openephys") | Some("oe") => Ok(Format::OpenEphys),
        Some(other) => Err(format!("unknown --format '{other}'")),
        None => Ok(default),
    }
}

/// Parses a `--source` spec, reading optional `--channels`/`--rate` from `opts`
/// to supply geometry for a raw `.bin` that has no sidecar.
///
/// Accepted forms: `emu`, `file:PATH` (a `.bin`/`.dat` path is auto-routed to the
/// raw reader), `bin:PATH` (an explicit raw SpikeGLX `.bin`), and
/// `intan:HOST:CMDPORT[:DATAPORT]`.
fn parse_source(spec: &str, opts: &Opts) -> Result<SourceSpec, String> {
    match spec.split_once(':') {
        Some(("bin", path)) => Ok(raw_bin_source(path, opts)?),
        Some(("file", path)) => {
            // A raw `.bin`/`.dat` under `file:` is auto-detected by extension and
            // routed to the raw reader (so it can carry CLI geometry); otherwise
            // it's a Zarr/Open Ephys directory.
            if has_raw_bin_extension(path) {
                raw_bin_source(path, opts)
            } else {
                Ok(SourceSpec::File(PathBuf::from(path)))
            }
        }
        Some(("intan", rest)) => Ok(SourceSpec::Intan(parse_intan(rest)?)),
        None if spec == "emu" => Ok(SourceSpec::Emu),
        None if spec == "file" => Err("--source file requires a path: file:PATH".to_string()),
        None if spec == "bin" => Err("--source bin requires a path: bin:PATH".to_string()),
        _ => Err(format!("unknown --source '{spec}'")),
    }
}

/// Builds a [`SourceSpec::RawBin`] for `path`, taking the optional channel
/// count + rate from the `--channels`/`--rate` flags (only used when the `.bin`
/// has no `.meta`/`.json` sidecar).
fn raw_bin_source(path: &str, opts: &Opts) -> Result<SourceSpec, String> {
    let channels = match opts.get("channels") {
        Some(v) => Some(
            v.parse::<u32>()
                .map_err(|_| "--channels must be an integer".to_string())?,
        ),
        None => None,
    };
    let rate = match opts.get("rate") {
        Some(v) => Some(
            v.parse::<f64>()
                .map_err(|_| "--rate must be a number".to_string())?,
        ),
        None => None,
    };
    Ok(SourceSpec::RawBin {
        path: PathBuf::from(path),
        channels,
        rate,
    })
}

/// Whether `path` ends in a raw-binary extension (`.bin`/`.dat`, case-insensitive).
fn has_raw_bin_extension(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("bin") || e.eq_ignore_ascii_case("dat"))
        .unwrap_or(false)
}

/// Parses the body of an `intan:HOST:CMDPORT[:DATAPORT]` source spec (the part
/// after the leading `intan:`). The data port defaults to `CMDPORT + 1`.
fn parse_intan(rest: &str) -> Result<IntanSpec, String> {
    let parts: Vec<&str> = rest.split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return Err("--source intan expects intan:HOST:CMDPORT[:DATAPORT]".to_string());
    }
    let host = parts[0].to_string();
    if host.is_empty() {
        return Err("--source intan host must not be empty".to_string());
    }
    let command_port: u16 = parts[1]
        .parse()
        .map_err(|_| "intan CMDPORT must be a port number".to_string())?;
    let data_port: u16 = match parts.get(2) {
        Some(p) => p
            .parse()
            .map_err(|_| "intan DATAPORT must be a port number".to_string())?,
        None => command_port
            .checked_add(1)
            .ok_or("intan CMDPORT+1 overflows; pass an explicit DATAPORT")?,
    };
    Ok(IntanSpec {
        host,
        command_port,
        data_port,
    })
}

fn parse_sink(spec: &str) -> Result<SinkSpec, String> {
    match spec.split_once(':') {
        Some(("zarr", path)) => Ok(SinkSpec {
            format: Format::Zarr,
            path: PathBuf::from(path),
        }),
        Some(("oebin", path)) | Some(("openephys", path)) => Ok(SinkSpec {
            format: Format::OpenEphys,
            path: PathBuf::from(path),
        }),
        _ => Err(format!("unknown --sink '{spec}' (use zarr:PATH or oebin:PATH)")),
    }
}

fn parse_stages(spec: &str) -> Result<PipelineStages, String> {
    let mut stages = PipelineStages {
        filter: false,
        car: false,
        detect: false,
    };
    for stage in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match stage {
            "filter" | "bandpass" => stages.filter = true,
            "car" => stages.car = true,
            "detect" | "spike" => stages.detect = true,
            other => return Err(format!("unknown pipeline stage '{other}'")),
        }
    }
    Ok(stages)
}

fn parse_run(opts: &Opts) -> Result<RunArgs, String> {
    let source = parse_source(opts.required("source")?, opts)?;
    let sink = parse_sink(opts.required("sink")?)?;
    let stages = match opts.get("pipeline") {
        Some(s) => parse_stages(s)?,
        None => PipelineStages {
            filter: true,
            car: true,
            detect: true,
        },
    };
    let closed_loop = opts.flag("closed-loop");
    if closed_loop && !stages.detect {
        return Err("--closed-loop requires the 'detect' pipeline stage".to_string());
    }
    Ok(RunArgs {
        source,
        sink,
        stages,
        channels: opts.parse_u32("channels", 8)?,
        rate_hz: opts.parse_f64("rate", 30_000.0)?,
        chunk: opts.parse_u32("chunk", 1024)?,
        frames: opts.parse_u64("frames", 100)?,
        low_hz: opts.parse_f64("low", 300.0)?,
        high_hz: opts.parse_f64("high", 6000.0)?,
        k: opts.parse_f64("k", 4.5)? as f32,
        amp_ua: opts.parse_i32("amp", 50)?,
        closed_loop,
    })
}

fn parse_demo(opts: &Opts) -> Result<DemoArgs, String> {
    Ok(DemoArgs {
        out: opts.get("out").map(PathBuf::from),
        channels: opts.parse_u32("channels", 8)?,
        rate_hz: opts.parse_f64("rate", 30_000.0)?,
        frames: opts.parse_u64("frames", 50)?,
    })
}

fn parse_record(opts: &Opts) -> Result<RecordArgs, String> {
    // An `intan:...` source overrides --device (it selects the live driver).
    let intan = match opts.get("source") {
        Some(spec) => match parse_source(spec, opts)? {
            SourceSpec::Intan(s) => Some(s),
            _ => return Err("record --source supports only intan:HOST:CMDPORT[:DATAPORT]".to_string()),
        },
        None => None,
    };
    let device = if intan.is_some() {
        DeviceKind::Intan
    } else {
        match opts.get("device") {
            Some("emu") | None => DeviceKind::Emu,
            Some("file") => DeviceKind::File,
            Some("intan") => return Err("--device intan requires --source intan:HOST:CMDPORT[:DATAPORT]".to_string()),
            Some(other) => return Err(format!("unknown --device '{other}'")),
        }
    };
    Ok(RecordArgs {
        out: PathBuf::from(opts.required("out")?),
        device,
        input: opts.get("input").map(PathBuf::from),
        intan,
        format: parse_format(opts, Format::Zarr)?,
        channels: opts.parse_u32("channels", 32)?,
        rate_hz: opts.parse_f64("rate", 30_000.0)?,
        chunk: opts.parse_u32("chunk", 1024)?,
        frames: opts.parse_u64("frames", 100)?,
        speed: opts.parse_f64("speed", 0.0)?,
    })
}

fn parse_replay(opts: &Opts) -> Result<ReplayArgs, String> {
    Ok(ReplayArgs {
        input: PathBuf::from(opts.required("input")?),
        format: match opts.get("format") {
            Some(_) => Some(parse_format(opts, Format::Zarr)?),
            None => None,
        },
        speed: opts.parse_f64("speed", 0.0)?,
        loop_playback: opts.flag("loop"),
    })
}

fn parse_process(opts: &Opts) -> Result<ProcessArgs, String> {
    let source = match opts.get("source") {
        Some(spec) => match parse_source(spec, opts)? {
            SourceSpec::Intan(s) => ProcessSource::Intan(s),
            // A raw `.bin`/`.dat` source is a recording too: route it through the
            // recording path (the `RecordingSource` auto-detects the format).
            SourceSpec::File(p) => ProcessSource::Recording(p),
            SourceSpec::RawBin { path, .. } => ProcessSource::Recording(path),
            SourceSpec::Emu => {
                return Err("process --source supports intan:... or a recording/bin path; use --input for a directory".to_string())
            }
        },
        None => ProcessSource::Recording(PathBuf::from(opts.required("input")?)),
    };
    Ok(ProcessArgs {
        source,
        channels: opts.parse_u32("channels", 32)?,
        rate_hz: opts.parse_f64("rate", 30_000.0)?,
        frames: opts.parse_u64("frames", 0)?,
        low_hz: opts.parse_f64("low", 300.0)?,
        high_hz: opts.parse_f64("high", 6000.0)?,
        car: !opts.flag("no-car"),
        k: opts.parse_f64("k", 4.5)? as f32,
    })
}

fn parse_sort(opts: &Opts) -> Result<SortArgs, String> {
    Ok(SortArgs {
        source: parse_source(opts.required("source")?, opts)?,
        out: PathBuf::from(opts.required("out")?),
        channels: opts.parse_u32("channels", 8)?,
        rate_hz: opts.parse_f64("rate", 30_000.0)?,
        frames: opts.parse_u64("frames", 50)?,
        low_hz: opts.parse_f64("low", 300.0)?,
        high_hz: opts.parse_f64("high", 6000.0)?,
        car: !opts.flag("no-car"),
        k: opts.parse_f64("k", 4.5)? as f32,
        // Cosine acceptance for the template matcher. Realistic extracellular
        // snippets (~8-18x noise sigma) are noisier than near-full-scale ones,
        // so a lenient default keeps a handful of well-separated units rather
        // than over-splitting into many singletons; raise it for cleaner data.
        threshold: opts.parse_f64("threshold", 0.6)? as f32,
        max_units: opts.parse_u32("max-units", 16)?,
        batch: opts.flag("batch"),
    })
}

fn parse_loop(opts: &Opts) -> Result<LoopArgs, String> {
    Ok(LoopArgs {
        input: PathBuf::from(opts.required("input")?),
        low_hz: opts.parse_f64("low", 300.0)?,
        high_hz: opts.parse_f64("high", 6000.0)?,
        amp_ua: opts.parse_i32("amp", 50)?,
        channel: match opts.get("channel") {
            Some(v) => Some(v.parse().map_err(|_| "--channel must be an integer".to_string())?),
            None => None,
        },
        k: opts.parse_f64("k", 4.5)? as f32,
    })
}

fn parse_info(opts: &Opts) -> Result<InfoArgs, String> {
    Ok(InfoArgs {
        input: PathBuf::from(opts.required("input")?),
    })
}

fn parse_monitor(opts: &Opts) -> Result<MonitorArgs, String> {
    let port = opts.parse_u32("port", 0)?;
    if port > u16::MAX as u32 {
        return Err("--port must be a valid TCP port (0..=65535)".to_string());
    }
    Ok(MonitorArgs {
        source: parse_source(opts.required("source")?, opts)?,
        channels: opts.parse_u32("channels", 8)?,
        rate_hz: opts.parse_f64("rate", 30_000.0)?,
        chunk: opts.parse_u32("chunk", 1024)?,
        frames: opts.parse_u64("frames", 0)?,
        duration_s: opts.parse_f64("duration", 0.0)?,
        port: port as u16,
        low_hz: opts.parse_f64("low", 300.0)?,
        high_hz: opts.parse_f64("high", 6000.0)?,
        car: !opts.flag("no-car"),
        k: opts.parse_f64("k", 4.5)? as f32,
        sort: opts.flag("sort"),
        no_open: opts.flag("no-open"),
    })
}

fn parse_intan_selftest(opts: &Opts) -> Result<IntanSelftestArgs, String> {
    Ok(IntanSelftestArgs {
        out: opts.get("out").map(PathBuf::from),
        channels: opts.parse_u32("channels", 8)?,
        rate_hz: opts.parse_f64("rate", 30_000.0)?,
        blocks: opts.parse_u64("blocks", 16)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_record_defaults() {
        let argv: Vec<String> = ["record", "--out", "/tmp/x"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let a = Args::parse(&argv).unwrap();
        match a.command {
            Command::Record(r) => {
                assert_eq!(r.out, PathBuf::from("/tmp/x"));
                assert_eq!(r.device, DeviceKind::Emu);
                assert_eq!(r.channels, 32);
                assert_eq!(r.format, Format::Zarr);
            }
            _ => panic!("expected record"),
        }
    }

    #[test]
    fn parses_flags_and_format() {
        let argv: Vec<String> = ["replay", "--input", "/r", "--format", "openephys", "--loop"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        match Args::parse(&argv).unwrap().command {
            Command::Replay(r) => {
                assert_eq!(r.format, Some(Format::OpenEphys));
                assert!(r.loop_playback);
            }
            _ => panic!("expected replay"),
        }
    }

    #[test]
    fn missing_required_errors() {
        let argv: Vec<String> = ["info"].iter().map(|s| s.to_string()).collect();
        assert!(Args::parse(&argv).is_err());
    }

    #[test]
    fn no_args_is_help() {
        assert_eq!(Args::parse(&[]).unwrap().command, Command::Help);
    }

    #[test]
    fn parses_bin_source_with_geometry() {
        let argv: Vec<String> = [
            "sort", "--source", "bin:/tmp/r.bin", "--out", "/tmp/s.npz", "--channels", "8",
            "--rate", "30000",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        match Args::parse(&argv).unwrap().command {
            Command::Sort(s) => match s.source {
                SourceSpec::RawBin { path, channels, rate } => {
                    assert_eq!(path, PathBuf::from("/tmp/r.bin"));
                    assert_eq!(channels, Some(8));
                    assert_eq!(rate, Some(30_000.0));
                }
                other => panic!("expected RawBin, got {other:?}"),
            },
            _ => panic!("expected sort"),
        }
    }

    #[test]
    fn file_bin_extension_auto_routes_to_rawbin() {
        // `file:PATH.bin` is auto-detected as a raw bin; geometry stays `None`
        // (no --channels/--rate given) so the sidecar is used.
        let argv: Vec<String> = ["monitor", "--source", "file:/data/rec.ap.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        match Args::parse(&argv).unwrap().command {
            Command::Monitor(m) => match m.source {
                SourceSpec::RawBin { path, channels, rate } => {
                    assert_eq!(path, PathBuf::from("/data/rec.ap.bin"));
                    assert_eq!(channels, None);
                    assert_eq!(rate, None);
                }
                other => panic!("expected RawBin, got {other:?}"),
            },
            _ => panic!("expected monitor"),
        }
        // A plain directory under `file:` stays a File source.
        let argv: Vec<String> = ["monitor", "--source", "file:/data/store.zarr"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        match Args::parse(&argv).unwrap().command {
            Command::Monitor(m) => assert!(matches!(m.source, SourceSpec::File(_))),
            _ => panic!("expected monitor"),
        }
    }
}
