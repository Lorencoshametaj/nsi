//! The canonical DSP pipeline: decode → bandpass → CAR → spike-detect.

use nsi_core::error::Result;
use nsi_core::frame::AcquisitionFrame;

use crate::buffer::ChunkBuffer;
use crate::car::CommonAverageReference;
use crate::detect::{SpikeDetector, SpikeDetectorConfig, SpikeEvent};
use crate::filter::BandpassFilter;

/// Configuration for a [`Pipeline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineConfig {
    /// Channel count of the stream.
    pub n_channels: usize,
    /// Sample rate (Hz) for filter design and timestamp math.
    pub sample_rate_hz: f64,
    /// Band-pass low edge (Hz).
    pub low_hz: f64,
    /// Band-pass high edge (Hz).
    pub high_hz: f64,
    /// Whether to apply common-average reference between filter and detect.
    pub apply_car: bool,
    /// Spike detector configuration.
    pub detector: SpikeDetectorConfig,
}

impl PipelineConfig {
    /// A sensible extracellular default: 300–6000 Hz band-pass, CAR on.
    #[must_use]
    pub fn extracellular(n_channels: usize, sample_rate_hz: f64) -> Self {
        Self {
            n_channels,
            sample_rate_hz,
            low_hz: 300.0,
            high_hz: 6000.0,
            apply_car: true,
            detector: SpikeDetectorConfig::default(),
        }
    }
}

/// The wired DSP pipeline. Owns all stage state and a reusable working buffer;
/// after construction, [`process_frame`](Pipeline::process_frame) allocates
/// only if the spike-event output vector grows.
pub struct Pipeline {
    config: PipelineConfig,
    buffer: ChunkBuffer,
    filter: BandpassFilter,
    car: CommonAverageReference,
    detector: SpikeDetector,
    sample_period_ns: u64,
}

impl Pipeline {
    /// Builds a pipeline for `config`.
    #[must_use]
    pub fn new(config: PipelineConfig) -> Self {
        let filter = BandpassFilter::new(
            config.n_channels,
            config.low_hz,
            config.high_hz,
            config.sample_rate_hz,
        );
        let detector = SpikeDetector::new(config.n_channels, config.detector);
        let sample_period_ns = if config.sample_rate_hz > 0.0 {
            (1.0e9 / config.sample_rate_hz).round() as u64
        } else {
            0
        };
        Self {
            config,
            buffer: ChunkBuffer::with_capacity(config.n_channels, 0),
            filter,
            car: CommonAverageReference::new(),
            detector,
            sample_period_ns,
        }
    }

    /// The configuration in effect.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Read-only view of the current working buffer (post-filter/CAR).
    #[inline]
    #[must_use]
    pub fn working_buffer(&self) -> &ChunkBuffer {
        &self.buffer
    }

    /// Resets all stateful stages (filter history, noise estimates, cursor).
    pub fn reset(&mut self) {
        self.filter.reset();
        self.detector.reset();
    }

    /// Runs one frame through the full pipeline, appending any detected spikes
    /// to `out`. Returns the number of spikes appended.
    pub fn process_frame(
        &mut self,
        frame: &AcquisitionFrame<'_>,
        out: &mut Vec<SpikeEvent>,
    ) -> Result<usize> {
        self.buffer.load_frame(frame)?;
        let nch = self.buffer.n_channels();
        let nsm = self.buffer.n_samples();
        let data = self.buffer.as_mut_slice();

        self.filter.process_chunk(data, nch, nsm);
        if self.config.apply_car {
            self.car.process_chunk(data, nch, nsm);
        }
        // (CAR is now the robust common-*median* reference; see `car.rs`.)
        let before = out.len();
        self.detector.process_chunk(
            self.buffer.as_slice(),
            nch,
            nsm,
            frame.header().t_mono_ns,
            self.sample_period_ns,
            out,
        );
        Ok(out.len() - before)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_core::frame::{AcquisitionFrameHeader, Dtype, FrameKind};

    #[test]
    fn pipeline_runs_end_to_end() {
        let mut cfg = PipelineConfig::extracellular(4, 30_000.0);
        cfg.detector.calibration_samples = 10;
        let mut pipe = Pipeline::new(cfg);

        // One chunk of 256 samples × 4 channels, interleaved i16, all zeros.
        let nch = 4usize;
        let nsm = 256usize;
        let payload = vec![0u8; nch * nsm * 2];
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = nch as u16;
        h.n_samples = nsm as u32;
        let frame = AcquisitionFrame::new(&h, &payload).unwrap();

        let mut out = Vec::new();
        let n = pipe.process_frame(&frame, &mut out).unwrap();
        assert_eq!(n, 0); // flat signal → no spikes
        assert_eq!(pipe.working_buffer().n_samples(), nsm);
    }
}
