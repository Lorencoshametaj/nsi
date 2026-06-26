//! `nsid record` — stream an emulator, file, or live Intan RHX device into a store.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nsi_core::device::{DeviceEvent, FrameSink, NeuralDevice, OverflowPolicy, StreamConfig};
use nsi_core::frame::{AcquisitionFrame, Dtype};
use nsi_core::version::Version;
use nsi_driver_emu::{SyntheticConfig, SyntheticDevice};
use nsi_driver_file::{FileReplayConfig, FileReplayDevice};
use nsi_driver_intan::{IntanRhxConfig, IntanRhxDevice};
use nsi_store::{OpenEphysWriter, RecordingMeta, WriterSink, ZarrWriter};

use crate::args::{DeviceKind, Format, RecordArgs};

/// Runs the `record` command.
pub fn run(args: &RecordArgs, out: &mut dyn Write) -> Result<(), String> {
    match args.device {
        DeviceKind::Emu => record_emu(args, out),
        DeviceKind::File => record_file(args, out),
        DeviceKind::Intan => record_intan(args, out),
    }
}

/// Builds the format-appropriate writer as a boxed [`WriterSink`].
fn make_writer(args: &RecordArgs, meta: RecordingMeta, chunk: u32) -> Result<Box<dyn WriterSink>, String> {
    match args.format {
        Format::Zarr => ZarrWriter::create(&args.out, meta, chunk as usize)
            .map(|w| Box::new(w) as Box<dyn WriterSink>)
            .map_err(|e| e.to_string()),
        Format::OpenEphys => OpenEphysWriter::create(&args.out, meta)
            .map(|w| Box::new(w) as Box<dyn WriterSink>)
            .map_err(|e| e.to_string()),
    }
}

#[allow(clippy::field_reassign_with_default)]
fn record_emu(args: &RecordArgs, out: &mut dyn Write) -> Result<(), String> {
    let rate_milli = (args.rate_hz * 1000.0).round() as u64;
    let mut cfg = SyntheticConfig::default();
    cfg.max_channels = args.channels;
    cfg.sample_rates_milli_hz = vec![rate_milli];
    cfg.dtypes = vec![Dtype::I16];
    cfg.stim_capable = false;
    let mut dev = SyntheticDevice::new(cfg);

    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels: args.channels,
        sample_rate_milli_hz: rate_milli,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: args.chunk,
    };
    dev.open(&scfg).map_err(|e| e.to_string())?;

    let meta = RecordingMeta::from_descriptor(dev.descriptor(), args.channels, args.rate_hz);
    let writer = make_writer(args, meta, args.chunk)?;

    dev.start(writer.as_ref()).map_err(|e| e.to_string())?;
    let frames = if args.frames == 0 { 100 } else { args.frames };
    for _ in 0..frames {
        dev.emit_chunk(writer.as_ref()).map_err(|e| e.to_string())?;
    }
    dev.stop().map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;

    let _ = writeln!(
        out,
        "recorded {} samples ({} frames x {} ch) -> {}",
        writer.samples_written(),
        frames,
        args.channels,
        args.out.display()
    );
    Ok(())
}

#[allow(clippy::field_reassign_with_default)]
fn record_file(args: &RecordArgs, out: &mut dyn Write) -> Result<(), String> {
    let input = args
        .input
        .as_ref()
        .ok_or("--input is required for --device file")?;
    let mut fcfg = FileReplayConfig::new(input);
    fcfg.chunk_samples = args.chunk;
    fcfg.speed_milli = (args.speed * 1000.0) as u64;
    let mut dev = FileReplayDevice::open_recording(fcfg).map_err(|e| e.to_string())?;
    let n_channels = dev.capabilities().max_channels;
    let rate_hz = dev.clock().nominal_rate_milli_hz as f64 / 1000.0;

    let mut scfg = StreamConfig::default();
    scfg.n_channels = n_channels;
    scfg.dtype = Dtype::I16;
    scfg.sample_rate_milli_hz = (rate_hz * 1000.0).round() as u64;
    scfg.chunk_samples = args.chunk;
    dev.open(&scfg).map_err(|e| e.to_string())?;

    let meta = RecordingMeta::from_descriptor(dev.descriptor(), n_channels, rate_hz);
    let writer = make_writer(args, meta, args.chunk)?;

    dev.start(writer.as_ref()).map_err(|e| e.to_string())?;
    while dev.emit_next(writer.as_ref()).map_err(|e| e.to_string())? {}
    dev.stop().map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;

    let _ = writeln!(
        out,
        "transcoded {} samples -> {}",
        writer.samples_written(),
        args.out.display()
    );
    Ok(())
}

/// A sink that forwards every frame to the store writer while counting frames
/// and noticing the device's `Stopped`/`Error` events, so the record loop can
/// run a live, push-driven device (the Intan reader thread) to completion.
struct CountingSink<'a> {
    inner: &'a dyn FrameSink,
    frames: AtomicU64,
    done: AtomicBool,
}

impl<'a> CountingSink<'a> {
    fn new(inner: &'a dyn FrameSink) -> Self {
        Self {
            inner,
            frames: AtomicU64::new(0),
            done: AtomicBool::new(false),
        }
    }
    fn frames(&self) -> u64 {
        self.frames.load(Ordering::SeqCst)
    }
    fn is_done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }
}

impl FrameSink for CountingSink<'_> {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        self.inner.on_frame(frame);
        self.frames.fetch_add(1, Ordering::SeqCst);
    }
    fn on_event(&self, event: &DeviceEvent) {
        if matches!(event, DeviceEvent::Stopped { .. } | DeviceEvent::Error { .. }) {
            self.done.store(true, Ordering::SeqCst);
        }
        self.inner.on_event(event);
    }
}

/// Records a live Intan RHX device: connect over TCP, stream waveform blocks
/// through the store writer until `--frames` blocks are captured (or the data
/// socket closes), then stop cleanly.
fn record_intan(args: &RecordArgs, out: &mut dyn Write) -> Result<(), String> {
    let spec = args
        .intan
        .as_ref()
        .ok_or("--device intan requires --source intan:HOST:CMDPORT[:DATAPORT]")?;
    let n_channels = args.channels;
    if n_channels == 0 {
        return Err("--channels must be >= 1 for the Intan source".to_string());
    }
    let rate_milli = (args.rate_hz * 1000.0).round() as u64;

    // Enable amplifier channels A-000.. by RHX native name (the driver maps the
    // decoded frame's channel order to this list).
    let channels: Vec<String> = (0..n_channels).map(|i| format!("A-{i:03}")).collect();
    let mut dcfg = IntanRhxConfig::new(channels, args.rate_hz.round() as u32);
    dcfg.host = spec.host.clone();
    dcfg.command_port = spec.command_port;
    dcfg.data_port = spec.data_port;
    let mut dev = IntanRhxDevice::new(dcfg);

    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels,
        sample_rate_milli_hz: rate_milli,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: args.chunk,
    };
    dev.open(&scfg).map_err(|e| e.to_string())?;

    let meta = RecordingMeta::from_descriptor(dev.descriptor(), n_channels, args.rate_hz);
    let writer = make_writer(args, meta, args.chunk)?;
    let sink = CountingSink::new(writer.as_ref());

    dev.start(&sink).map_err(|e| e.to_string())?;

    // `--frames 0` means "until the data socket closes". Cap the wait so a hung
    // peer cannot block the CLI forever.
    let target = args.frames;
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if sink.is_done() {
            break;
        }
        if target != 0 && sink.frames() >= target {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    dev.stop().map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;

    let _ = writeln!(
        out,
        "recorded {} samples ({} blocks x {} ch) from intan:{}:{}:{} -> {}",
        writer.samples_written(),
        sink.frames(),
        n_channels,
        spec.host,
        spec.command_port,
        spec.data_port,
        args.out.display()
    );
    Ok(())
}
