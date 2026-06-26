//! `nsid loop` — closed-loop spike-triggered stim over a recording.
//!
//! Reads a recording, runs the DSP pipeline to detect spikes, and drives a
//! [`ClosedLoop`](nsi_loop::ClosedLoop) against a stim-capable emulator device,
//! reporting the spike-to-stim round-trip latency.

use std::io::Write;

use nsi_core::device::{NeuralDevice, OverflowPolicy, StreamConfig};
use nsi_core::frame::{AcquisitionFrame, Dtype};
use nsi_core::version::Version;
use nsi_driver_emu::{SyntheticConfig, SyntheticDevice};
use nsi_driver_file::RecordingSource;
use nsi_dsp::{Pipeline, PipelineConfig, SpikeEvent};
use nsi_loop::{ClosedLoop, ClosedLoopConfig, StimTargeting, StimTemplate, TriggerPolicy};

use crate::args::LoopArgs;
use crate::cmd::make_i16_header;

const CHUNK: usize = 1024;

/// Runs the `loop` command.
#[allow(clippy::field_reassign_with_default)]
pub fn run(args: &LoopArgs, out: &mut dyn Write) -> Result<(), String> {
    let src = RecordingSource::open(&args.input, None).map_err(|e| e.to_string())?;
    let n_channels = src.n_channels();
    let rate_hz = src.sample_rate_hz();
    let total = src.n_samples();

    // DSP pipeline.
    let mut pcfg = PipelineConfig::extracellular(n_channels as usize, rate_hz);
    pcfg.low_hz = args.low_hz;
    pcfg.high_hz = args.high_hz;
    pcfg.detector.k = args.k;
    pcfg.detector.calibration_samples = pcfg.detector.calibration_samples.min(total as u32 / 4 + 1);
    let mut pipe = Pipeline::new(pcfg);

    // A stim-capable emulator as the loop's effector.
    let mut ecfg = SyntheticConfig::default();
    ecfg.max_channels = n_channels.max(1);
    ecfg.stim_capable = true;
    let mut device = SyntheticDevice::new(ecfg);
    // Open it so it is in a legal state; emulator stimulate() works regardless.
    let scfg = StreamConfig {
        version: Version::CORE_V0,
        n_channels: n_channels.max(1),
        sample_rate_milli_hz: 30_000_000,
        dtype: Dtype::I16,
        planar: false,
        clock_source: None,
        overflow_policy: OverflowPolicy::DropWithGap,
        chunk_samples: CHUNK as u32,
    };
    let _ = device.open(&scfg);

    let trigger = match args.channel {
        Some(ch) => TriggerPolicy::OnChannel(ch),
        None => TriggerPolicy::EverySpike,
    };
    let lcfg = ClosedLoopConfig {
        trigger,
        template: StimTemplate {
            amplitude_uA: args.amp_ua,
            ..StimTemplate::default()
        },
        targeting: StimTargeting::SpikingChannel,
        refractory_ns: 0,
        latency_capacity: 8192,
    };
    let mut closed = ClosedLoop::new(lcfg);

    let mut spikes: Vec<SpikeEvent> = Vec::new();
    let mut cursor = 0u64;
    let mut payload: Vec<u8> = Vec::new();
    while cursor < total {
        let count = ((total - cursor) as usize).min(CHUNK);
        let samples = src
            .read_interleaved(cursor, count)
            .map_err(|e| e.to_string())?;
        payload.clear();
        for v in &samples {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut header = make_i16_header(n_channels as u16, count as u32, 0);
        header.device_clock_ts = cursor;
        header.t_mono_ns = if rate_hz > 0.0 {
            (cursor as f64 * 1.0e9 / rate_hz).round() as u64
        } else {
            0
        };
        let frame = AcquisitionFrame::new(&header, &payload).map_err(|e| e.to_string())?;

        spikes.clear();
        pipe.process_frame(&frame, &mut spikes)
            .map_err(|e| e.to_string())?;
        closed
            .on_spikes(&spikes, &mut device)
            .map_err(|e| e.to_string())?;
        cursor += count as u64;
    }

    let stats = closed.latency();
    let _ = writeln!(
        out,
        "closed loop: {} stims issued ({} accepted)",
        closed.fired(),
        closed.accepted()
    );
    let _ = writeln!(
        out,
        "round-trip latency (ns): min={} mean={} p99={} max={} n={}",
        stats.min_ns, stats.mean_ns, stats.p99_ns, stats.max_ns, stats.count
    );
    Ok(())
}
