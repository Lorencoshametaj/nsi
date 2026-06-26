//! The `nsid` subcommand implementations.

pub mod demo;
pub mod info;
pub mod intan_selftest;
pub mod loop_cmd;
pub mod monitor;
pub mod process;
pub mod record;
pub mod replay;
pub mod run;
pub mod sort;

use nsi_core::frame::{AcquisitionFrameHeader, Dtype, FrameKind};

use crate::args::Format;

/// Maps a CLI [`Format`] to an `nsi_driver_file` source format.
pub(crate) fn to_source_format(f: Format) -> nsi_driver_file::SourceFormat {
    match f {
        Format::Zarr => nsi_driver_file::SourceFormat::Zarr,
        Format::OpenEphys => nsi_driver_file::SourceFormat::OpenEphys,
    }
}

/// Builds a borrowed acquisition frame over a header + interleaved-i16 payload,
/// for feeding interleaved samples (read from a store) into a [`FrameSink`] or
/// the DSP pipeline.
pub(crate) fn make_i16_header(n_channels: u16, n_samples: u32, device_id: u32) -> AcquisitionFrameHeader {
    let mut h = AcquisitionFrameHeader::zeroed();
    h.frame_kind = FrameKind::Acquisition as u8;
    h.dtype = Dtype::I16 as u8;
    h.n_channels = n_channels;
    h.n_samples = n_samples;
    h.device_id = device_id;
    h
}
