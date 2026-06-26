//! # nsi-runtime — the NSI in-process runtime
//!
//! The runtime sits *above* the locked [`nsi-core`](nsi_core) contract and
//! *below* application code. It owns the moving parts the core deliberately
//! leaves abstract: how frames travel from an RT producer to consumers, how
//! devices are discovered and bound, how zero-copy buffers are loaned and
//! recycled, how raw device clocks are disciplined onto a common base, and how
//! a single producer fans frames out to many [`FrameSink`](nsi_core::FrameSink)s.
//!
//! ## Modules
//!
//! - [`ring`] — a lock-free, cache-line-padded **SPSC** ring buffer for
//!   handing fixed-size records (e.g. frame slots) from one producer thread to
//!   one consumer thread with no locks and no allocation after construction.
//! - [`pool`] — a pre-allocated **loaned-message pool**: borrow a slot, fill
//!   it, publish it, and release it back to the free list. Backs zero-copy
//!   frame delivery.
//! - [`table`] — the [`DeviceTable`](table::DeviceTable): probe drivers and
//!   bind [`NeuralDevice`](nsi_core::NeuralDevice)s by id.
//! - [`clock`] — the [`ClockService`](clock::ClockService): a per-domain
//!   offset + drift + uncertainty model that disciplines raw device clocks onto
//!   a common timebase and publishes [`ClockInfo`](nsi_core::ClockInfo).
//! - [`dispatch`] — the [`FanOut`](dispatch::FanOut) frame-sink dispatcher with
//!   per-edge [`OverflowPolicy`](nsi_core::OverflowPolicy).
//!
//! ## Invariants
//!
//! - **`std`/`core` only.** No external dependencies; concurrency primitives
//!   are hand-rolled on [`core::sync::atomic`].
//! - **The hot path never allocates or locks.** All buffers are pre-allocated
//!   at configuration time; steady-state publish/consume touch only atomics.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod clock;
pub mod dispatch;
pub mod pool;
pub mod ring;
pub mod table;

// ---------------------------------------------------------------------------
// Curated re-exports.
// ---------------------------------------------------------------------------

pub use clock::{ClockService, DomainModel};
pub use dispatch::FanOut;
pub use pool::{Loan, MessagePool, PoolError};
pub use ring::{spsc, RingConsumer, RingProducer};
pub use table::{DeviceEntry, DeviceTable, Probe};

/// A cache line on the dominant targets (x86-64, aarch64). Used to pad
/// concurrently-mutated atomics apart so producer and consumer never share a
/// line (false sharing kills the SPSC fast path).
pub const CACHE_LINE: usize = 64;
