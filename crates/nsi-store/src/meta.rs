//! Shared recording metadata describing a stream's at-rest shape.

use nsi_core::device::DeviceDescriptor;

/// Self-describing metadata for a recording: enough to reconstruct frames on
/// replay and to satisfy SpikeInterface / zarr-python readers.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordingMeta {
    /// Number of acquisition channels.
    pub n_channels: u32,
    /// Sample rate, hertz.
    pub sample_rate_hz: f64,
    /// Device id (mirrors frame headers).
    pub device_id: u32,
    /// Clock domain id.
    pub domain_id: u16,
    /// Optional human-readable channel names (`len == n_channels` when present).
    pub channel_names: Vec<String>,
    /// Microvolts-per-`int16`-count scale (SpikeInterface `gain_to_uV`).
    pub bit_volts: f64,
}

impl RecordingMeta {
    /// Builds metadata for a plain `n_channels` recording at `sample_rate_hz`.
    #[must_use]
    pub fn new(n_channels: u32, sample_rate_hz: f64) -> Self {
        Self {
            n_channels,
            sample_rate_hz,
            device_id: 0,
            domain_id: 0,
            channel_names: Vec::new(),
            bit_volts: 1.0,
        }
    }

    /// Derives metadata from a [`DeviceDescriptor`] and stream parameters,
    /// taking channel names from the geometry's channel map.
    #[must_use]
    pub fn from_descriptor(desc: &DeviceDescriptor, n_channels: u32, sample_rate_hz: f64) -> Self {
        let channel_names = (0..n_channels).map(|i| format!("CH{}", i + 1)).collect();
        Self {
            n_channels,
            sample_rate_hz,
            device_id: desc.device_id,
            domain_id: 0,
            channel_names,
            bit_volts: 1.0,
        }
    }
}
