//! `nsid info` — print recording metadata.

use std::io::Write;

use nsi_driver_file::{RecordingSource, SourceFormat};

use crate::args::InfoArgs;

/// Runs the `info` command.
pub fn run(args: &InfoArgs, out: &mut dyn Write) -> Result<(), String> {
    let fmt = SourceFormat::detect(&args.input);
    let src = RecordingSource::open(&args.input, None).map_err(|e| e.to_string())?;
    let rate = src.sample_rate_hz();
    let n = src.n_samples();
    let secs = if rate > 0.0 { n as f64 / rate } else { 0.0 };
    let _ = writeln!(out, "path:        {}", args.input.display());
    let _ = writeln!(
        out,
        "format:      {}",
        match fmt {
            Some(SourceFormat::Zarr) => "zarr",
            Some(SourceFormat::OpenEphys) => "openephys",
            Some(SourceFormat::RawBin) => "rawbin (spikeglx)",
            None => "unknown",
        }
    );
    let _ = writeln!(out, "channels:    {}", src.n_channels());
    let _ = writeln!(out, "sample_rate: {rate} Hz");
    let _ = writeln!(out, "samples/ch:  {n}");
    let _ = writeln!(out, "duration:    {secs:.3} s");
    Ok(())
}
