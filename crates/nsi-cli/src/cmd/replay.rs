//! `nsid replay` — replay a recording, reporting frame/sample throughput.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use nsi_core::device::{DeviceEvent, FrameSink, NeuralDevice, StreamConfig};
use nsi_core::frame::{AcquisitionFrame, Dtype};
use nsi_driver_file::{FileReplayConfig, FileReplayDevice};

use crate::args::ReplayArgs;
use crate::cmd::to_source_format;

/// A sink that counts frames and samples; never retains the borrowed frame.
#[derive(Default)]
struct CountingSink {
    frames: AtomicU64,
    samples: AtomicU64,
}

impl FrameSink for CountingSink {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        self.frames.fetch_add(1, Ordering::Relaxed);
        self.samples
            .fetch_add(frame.header().n_samples as u64, Ordering::Relaxed);
    }
    fn on_event(&self, _event: &DeviceEvent) {}
}

/// Runs the `replay` command.
#[allow(clippy::field_reassign_with_default)]
pub fn run(args: &ReplayArgs, out: &mut dyn Write) -> Result<(), String> {
    let mut fcfg = FileReplayConfig::new(&args.input);
    fcfg.format = args.format.map(to_source_format);
    fcfg.speed_milli = (args.speed * 1000.0) as u64;
    fcfg.loop_playback = args.loop_playback;
    let mut dev = FileReplayDevice::open_recording(fcfg).map_err(|e| e.to_string())?;

    let n_channels = dev.capabilities().max_channels;
    let rate_milli = dev.clock().nominal_rate_milli_hz;
    let mut scfg = StreamConfig::default();
    scfg.n_channels = n_channels;
    scfg.dtype = Dtype::I16;
    scfg.sample_rate_milli_hz = rate_milli;
    scfg.chunk_samples = 1024;
    dev.open(&scfg).map_err(|e| e.to_string())?;

    let sink = CountingSink::default();
    dev.start(&sink).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    // Looping replay would never terminate; cap it at one pass for the CLI.
    while dev.emit_next(&sink).map_err(|e| e.to_string())? {
        if args.loop_playback {
            break;
        }
    }
    let elapsed = t0.elapsed();
    dev.stop().map_err(|e| e.to_string())?;

    let _ = writeln!(
        out,
        "replayed {} frames, {} samples/ch in {:.3} s",
        sink.frames.load(Ordering::Relaxed),
        sink.samples.load(Ordering::Relaxed),
        elapsed.as_secs_f64()
    );
    Ok(())
}
