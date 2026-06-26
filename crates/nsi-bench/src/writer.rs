//! A stub at-rest writer modelling an NWB/Zarr sink.
//!
//! This stands in for the storage tier the runtime feeds. A real implementation
//! would chunk-compress the payload into a Zarr store inside an NWB container;
//! here we model the *cost shape* without pulling in any external dependency:
//! the writer touches every payload byte (a checksum fold) so the consumer
//! thread does representative work, and accounts bytes/frames written.
//!
//! It deliberately performs no I/O — the harness measures the pipeline and the
//! consumer's per-frame service cost, not disk bandwidth. The byte-touch loop
//! is what a compressor's input scan would cost at minimum.

use nsi_core::frame::AcquisitionFrame;

/// A stub NWB/Zarr writer: accounts frames/bytes and folds payloads.
///
/// Single-threaded; owned by the consumer thread. Not a [`FrameSink`] itself —
/// the runtime [`Consumer`](crate::runtime::Consumer) drains the ring and calls
/// [`write_frame`](StubWriter::write_frame) here, so the at-rest tier is off the
/// device RT thread by construction.
#[derive(Debug, Default)]
pub struct StubWriter {
    frames_written: u64,
    bytes_written: u64,
    /// Running fold over all payload bytes — defeats dead-code elimination and
    /// models a compressor's mandatory input scan.
    checksum: u64,
    /// Largest single payload seen (bytes) — sanity/telemetry.
    max_payload: usize,
}

impl StubWriter {
    /// Constructs an empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// "Writes" one frame: folds the payload into the checksum and accounts it.
    ///
    /// Models the minimum cost of a chunk-compressing Zarr writer (a full input
    /// scan) without performing real I/O or allocation.
    #[inline]
    pub fn write_frame(&mut self, frame: &AcquisitionFrame<'_>) {
        let payload = frame.payload();
        let mut acc = self.checksum;
        // Fold in word-sized strides; tail handled byte-wise.
        let chunks = payload.chunks_exact(8);
        let rem = chunks.remainder();
        for c in chunks {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            acc = acc.rotate_left(5) ^ w;
        }
        for &b in rem {
            acc = acc.rotate_left(5) ^ u64::from(b);
        }
        self.checksum = acc;

        self.frames_written += 1;
        self.bytes_written += payload.len() as u64;
        self.max_payload = self.max_payload.max(payload.len());
    }

    /// Total frames written.
    #[must_use]
    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    /// Total payload bytes written.
    #[must_use]
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Accumulated payload checksum (telemetry; prevents DCE).
    #[must_use]
    pub fn checksum(&self) -> u64 {
        self.checksum
    }

    /// Largest single payload observed, in bytes.
    #[must_use]
    pub fn max_payload(&self) -> usize {
        self.max_payload
    }
}
