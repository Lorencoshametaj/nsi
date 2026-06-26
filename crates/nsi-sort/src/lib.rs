//! # nsi-sort — streaming + batch spike sorting over NSI
//!
//! A small, dependency-free spike sorter that consumes the
//! [`SpikeEvent`](nsi_dsp::SpikeEvent)s emitted by [`nsi_dsp`]'s detector and
//! the band-pass/CAR'd **working buffer** it leaves behind, assigns each spike
//! to a *unit* by **template matching**, and emits a SpikeInterface-readable
//! [`Sorting`] result.
//!
//! ## What it does
//!
//! - [`snippet`] — extracts a fixed multi-channel waveform window around each
//!   detected peak (default `-16..+32` samples on the detection channel plus a
//!   neighbourhood of channels) from a channel-major working buffer.
//! - [`matcher`] — an **online** template matcher: for each snippet it computes
//!   a normalised similarity (cosine / normalised cross-correlation) against a
//!   bounded set of learned unit templates, assigns to the best match above an
//!   acceptance threshold, or spawns a new unit; it updates the matched
//!   template as a running mean and enforces a per-unit refractory period. The
//!   steady state is allocation-disciplined (templates and scratch are sized
//!   once).
//! - [`sort`] — a [`Sorter`] that wraps the matcher for streaming use, plus a
//!   two-pass **batch** [`batch_sort`] that collects all snippets, learns
//!   templates, then relabels — reusing the same online matcher for the second
//!   pass for higher-quality, order-independent assignments.
//! - [`result`] — the [`Sorting`] result type (units, each with a spike train
//!   of absolute sample indices + timestamps).
//! - [`npz`] / [`npy`] — a hand-rolled NumPy `.npy` writer and a stored
//!   (uncompressed) `.npz` zip that matches SpikeInterface's
//!   `NpzSortingExtractor` layout, so the result opens with `read_npz_sorting`.
//!   A JSON sidecar ([`Sorting::write_json`]) is always written alongside so the
//!   result is never lost even if a reader rejects the npz.
//!
//! ## Invariants
//!
//! - **std/core only**, no external dependencies.
//! - **No allocation on the per-spike online path** once the matcher's unit
//!   table and scratch snippet are sized for the stream's
//!   `(n_template_channels, window_len)`.
//!
//! [`SpikeEvent`]: nsi_dsp::SpikeEvent

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod matcher;
pub mod npy;
pub mod npz;
pub mod result;
pub mod snippet;
pub mod sort;

pub use matcher::{MatchOutcome, OnlineMatcher, SorterConfig};
pub use result::{Sorting, Unit};
pub use snippet::{Snippet, SnippetExtractor, SnippetWindow};
pub use sort::{batch_sort, Sorter};
