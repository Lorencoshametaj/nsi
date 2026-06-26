//! # nsi-loop — a closed-loop spike-triggered stimulation controller
//!
//! [`ClosedLoop`] is the canonical NSI closed-loop primitive: it consumes
//! [`SpikeEvent`](nsi_dsp::SpikeEvent)s produced by the DSP pipeline and, when a
//! configurable trigger condition fires, issues a
//! [`StimulationCommand`](nsi_core::stim::StimulationCommand) via a
//! [`NeuralDevice`](nsi_core::device::NeuralDevice)'s
//! [`stimulate`](nsi_core::device::NeuralDevice::stimulate). It measures the
//! spike-to-stim **round-trip latency** and reports `min` / `mean` / `p99`.
//!
//! The trigger ([`TriggerPolicy`]) and the emitted pulse parameters
//! ([`StimTemplate`]) are explicit and simple; this crate provides the wiring
//! and the latency instrumentation, not a neuroscience model.
//!
//! ## Invariants
//!
//! - **std/core only** plus `nsi-core` and `nsi-dsp`.
//! - Latency is measured with [`std::time::Instant`] around the `stimulate`
//!   call; the histogram is a fixed-capacity reservoir, so steady-state stepping
//!   does not allocate.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod controller;
pub mod latency;
pub mod trigger;

pub use controller::{ClosedLoop, ClosedLoopConfig, StimTargeting, StimTemplate};
pub use latency::{LatencyStats, LatencyTracker};
pub use trigger::TriggerPolicy;
