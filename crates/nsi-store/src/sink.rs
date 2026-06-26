//! The [`WriterSink`] trait: a finishable [`FrameSink`] storage writer.

use nsi_core::device::FrameSink;
use nsi_core::error::Result;

/// A storage writer that consumes acquisition frames and finalises an at-rest
/// recording.
///
/// `WriterSink` extends [`FrameSink`] (so a writer can be wired directly into a
/// runtime fan-out) with a [`finish`](WriterSink::finish) call that flushes
/// buffered data and writes any trailing metadata (array shapes, sample counts).
///
/// Because [`FrameSink::on_frame`] takes `&self`, writers use interior
/// mutability (e.g. a `Mutex` around the file handle and counters). This is the
/// at-rest lane, not the RT hot path; modest synchronisation is acceptable here.
pub trait WriterSink: FrameSink {
    /// Flushes buffered samples and finalises metadata. Idempotent: a second
    /// call is a no-op. After `finish`, further frames are ignored.
    fn finish(&self) -> Result<()>;

    /// Total samples-per-channel written so far.
    fn samples_written(&self) -> u64;
}
