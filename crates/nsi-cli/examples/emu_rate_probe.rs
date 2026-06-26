//! Probe the emulator's detected spike rate through the DSP pipeline at a few
//! detector thresholds — a quick sanity check that the common-median reference
//! and detector defaults yield a realistic per-channel firing rate.

use std::sync::Mutex;
use nsi_core::device::{DeviceEvent, FrameSink, NeuralDevice, OverflowPolicy, StreamConfig};
use nsi_core::frame::{AcquisitionFrame, Dtype};
use nsi_core::version::Version;
use nsi_dsp::{Pipeline, PipelineConfig, SpikeEvent};
use nsi_driver_emu::{SyntheticConfig, SyntheticDevice};

struct PipeSink { pipe: Mutex<Pipeline>, spikes: Mutex<Vec<SpikeEvent>> }
impl FrameSink for PipeSink {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let mut p = self.pipe.lock().unwrap();
        let mut out = Vec::new();
        p.process_frame(frame, &mut out).unwrap();
        self.spikes.lock().unwrap().extend(out);
    }
    fn on_event(&self, _e: &DeviceEvent) {}
}

fn run(n_channels: u32, apply_car: bool, k: f32, refr: u32, secs: usize) -> f64 {
    let rate = 30_000.0;
    let chunk = 3000u32;
    let cfg = SyntheticConfig::default();
    let mut dev = SyntheticDevice::new(cfg);
    let scfg = StreamConfig {
        version: Version::CORE_V0, n_channels,
        sample_rate_milli_hz: (rate*1000.0) as u64, dtype: Dtype::I16, planar: false,
        clock_source: None, overflow_policy: OverflowPolicy::DropWithGap, chunk_samples: chunk,
    };
    dev.open(&scfg).unwrap();
    let mut pcfg = PipelineConfig::extracellular(n_channels as usize, rate);
    pcfg.apply_car = apply_car;
    pcfg.detector.k = k;
    pcfg.detector.refractory_samples = refr;
    pcfg.detector.calibration_samples = 30_000;
    let sink = PipeSink { pipe: Mutex::new(Pipeline::new(pcfg)), spikes: Mutex::new(Vec::new()) };
    dev.start(&sink).unwrap();
    let total = rate as usize * secs;
    for _ in 0..(total / chunk as usize) { dev.emit_chunk(&sink).unwrap(); }
    let spikes = sink.spikes.lock().unwrap();
    let counted = spikes.iter().filter(|s| s.sample_index >= 30_000).count();
    counted as f64 / (n_channels as f64 * (secs as f64 - 1.0))
}

fn main() {
    println!("CAR on,  8ch  k=4.5  refr=60: {:.1} Hz", run(8, true, 4.5, 60, 12));
    println!("CAR on,  8ch  k=8.0  refr=60: {:.1} Hz", run(8, true, 8.0, 60, 12));
    println!("CAR on,  8ch  k=12.0 refr=60: {:.1} Hz", run(8, true, 12.0, 60, 12));
}
