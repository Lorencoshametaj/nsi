//! The runtime pipeline: a bounded, lock-light SPSC hand-off.
//!
//! This models the role the (not-yet-present) `nsi-runtime` crate will play: it
//! is the [`FrameSink`] the device drives on the RT thread, and it owns the
//! bounded queue that decouples the producer from the at-rest writer.
//!
//! ## Hot-path discipline
//!
//! [`Pipeline`] *is* the [`FrameSink`]. Its [`on_frame`](FrameSink::on_frame)
//! runs on the device RT thread and must not allocate, lock, or syscall. It
//! therefore copies the borrowed frame into a **pre-allocated** slot of an SPSC
//! ring (one `memcpy`, no allocation) and publishes it with a release store.
//! Overflow is surfaced, never silent: on a full ring it bumps a dropped
//! counter per [`OverflowPolicy::DropWithGap`](nsi_core::device::OverflowPolicy::DropWithGap).
//!
//! A separate consumer ([`Consumer`]) drains the ring on the writer thread,
//! handing each frame to the [`StubWriter`](crate::writer::StubWriter) and
//! recording delivery jitter.
//!
//! The SPSC ring is implemented here from `std` atomics — no `crossbeam`.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use nsi_core::device::{DeviceEvent, FrameSink};
use nsi_core::frame::{AcquisitionFrame, AcquisitionFrameHeader};

use crate::clock_src::MonoEpoch;

/// One ring slot: a fixed-capacity header + payload buffer, allocated once.
struct Slot {
    header: AcquisitionFrameHeader,
    /// Pre-allocated to the stream's max payload size; `len` bytes are live.
    payload: Vec<u8>,
    /// Live payload length for this slot.
    len: usize,
    /// `MonoEpoch` ns at the moment the producer published this slot.
    enqueued_ns: u64,
}

impl Slot {
    fn with_capacity(payload_cap: usize) -> Self {
        Self {
            header: AcquisitionFrameHeader::zeroed(),
            payload: vec![0u8; payload_cap],
            len: 0,
            enqueued_ns: 0,
        }
    }
}

/// Shared state of the SPSC ring. The slots are never reallocated after
/// construction; producer and consumer coordinate purely through the atomic
/// `head` (write index) and `tail` (read index).
struct Ring {
    /// Pre-allocated slots; length is a power of two for cheap masking.
    slots: Vec<std::cell::UnsafeCell<Slot>>,
    mask: usize,
    /// Producer write cursor (monotonic, wraps via `mask`).
    head: AtomicUsize,
    /// Consumer read cursor (monotonic, wraps via `mask`).
    tail: AtomicUsize,
    /// Frames dropped because the ring was full (DropWithGap policy).
    dropped: AtomicU64,
    /// Epoch shared by producer (enqueue stamp) and consumer (dequeue stamp).
    epoch: MonoEpoch,
}

// SAFETY: `Ring` is a single-producer/single-consumer queue. Each slot is
// written only by the producer while the slot is in the `[tail, head)`-free
// region and read only by the consumer after a release/acquire hand-off on
// `head`/`tail`. The `UnsafeCell` access is therefore never concurrent for the
// same slot, so sharing `Ring` across the two threads is sound.
unsafe impl Sync for Ring {}
unsafe impl Send for Ring {}

impl Ring {
    fn new(depth: usize, payload_cap: usize) -> Self {
        let cap = depth.max(2).next_power_of_two();
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(std::cell::UnsafeCell::new(Slot::with_capacity(payload_cap)));
        }
        Self {
            slots,
            mask: cap - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            dropped: AtomicU64::new(0),
            epoch: MonoEpoch::now(),
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.mask + 1
    }
}

/// The producer side: a [`FrameSink`] driven on the device RT thread.
///
/// Cloneable handle is not provided — a sink is bound to exactly one RT thread,
/// matching the SPSC contract. Construct a [`Pipeline`] and split it into
/// `(Pipeline, Consumer)` with [`Pipeline::new`].
pub struct Pipeline {
    ring: Arc<Ring>,
    /// Best-effort count of events observed (gaps, overflow, …).
    event_count: AtomicU64,
}

impl Pipeline {
    /// Builds a pipeline with a ring of `ring_depth` slots, each sized to hold
    /// `max_payload_bytes`. Returns the producer-side [`Pipeline`] (a
    /// [`FrameSink`]) and the [`Consumer`] that drains it.
    #[must_use]
    pub fn new(ring_depth: usize, max_payload_bytes: usize) -> (Pipeline, Consumer) {
        let ring = Arc::new(Ring::new(ring_depth, max_payload_bytes));
        let consumer = Consumer {
            ring: Arc::clone(&ring),
        };
        let pipeline = Pipeline {
            ring,
            event_count: AtomicU64::new(0),
        };
        (pipeline, consumer)
    }

    /// Number of frames the producer dropped because the ring was full.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.ring.dropped.load(Ordering::Relaxed)
    }

    /// Number of out-of-band events observed.
    #[must_use]
    pub fn event_count(&self) -> u64 {
        self.event_count.load(Ordering::Relaxed)
    }
}

impl FrameSink for Pipeline {
    /// Hot path. Copies the borrowed frame into a pre-allocated ring slot and
    /// publishes it. No allocation, no lock, no syscall.
    #[inline]
    fn on_frame(&self, frame: &AcquisitionFrame<'_>) {
        let ring = &*self.ring;
        let head = ring.head.load(Ordering::Relaxed);
        let tail = ring.tail.load(Ordering::Acquire);

        // Full? Ring holds `capacity - 1` to keep head==tail unambiguous.
        if head.wrapping_sub(tail) >= ring.capacity() - 1 {
            // DropWithGap: surface the drop, do not block.
            ring.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }

        let idx = head & ring.mask;
        let payload = frame.payload();

        // SAFETY: SPSC invariant — only the producer writes this slot, and the
        // slot at `head & mask` is outside the consumer's `[tail, head)` live
        // window until we publish via the release store on `head` below.
        let slot = unsafe { &mut *ring.slots[idx].get() };

        let n = payload.len().min(slot.payload.len());
        slot.header = *frame.header();
        slot.payload[..n].copy_from_slice(&payload[..n]);
        slot.len = n;
        slot.enqueued_ns = ring.epoch.elapsed_ns();

        // Publish: release so the consumer's acquire-load of `head` sees the
        // slot writes above.
        ring.head.store(head.wrapping_add(1), Ordering::Release);
    }

    /// Off the steady-state path; modest bookkeeping is acceptable here.
    fn on_event(&self, _event: &DeviceEvent) {
        self.event_count.fetch_add(1, Ordering::Relaxed);
    }
}

/// The consumer side: drains the SPSC ring on the writer thread.
pub struct Consumer {
    ring: Arc<Ring>,
}

/// One dequeued frame, presented to the consumer callback as a borrowed view
/// plus the producer's enqueue timestamp (for delivery-jitter measurement).
pub struct Dequeued<'a> {
    /// Borrowed zero-copy view over the slot's header + live payload.
    pub frame: AcquisitionFrame<'a>,
    /// `MonoEpoch` ns when the producer published this frame.
    pub enqueued_ns: u64,
}

impl Consumer {
    /// Attempts to dequeue one frame, invoking `f` with a borrowed view if one
    /// is available. Returns `true` if a frame was processed.
    ///
    /// The borrow is valid only for the duration of `f` — matching the
    /// zero-copy [`AcquisitionFrame`] contract.
    pub fn try_drain_one<R>(&self, f: impl FnOnce(Dequeued<'_>) -> R) -> Option<R> {
        let ring = &*self.ring;
        let tail = ring.tail.load(Ordering::Relaxed);
        let head = ring.head.load(Ordering::Acquire);
        if tail == head {
            return None; // empty
        }

        let idx = tail & ring.mask;
        // SAFETY: SPSC invariant — this slot is in the live `[tail, head)`
        // window, so the producer is not writing it; the consumer has exclusive
        // read access until it advances `tail` (release store) below.
        let slot = unsafe { &*ring.slots[idx].get() };

        let view = AcquisitionFrame::new_unchecked(&slot.header, &slot.payload[..slot.len]);
        let out = f(Dequeued {
            frame: view,
            enqueued_ns: slot.enqueued_ns,
        });

        // Release the slot back to the producer.
        ring.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(out)
    }

    /// `MonoEpoch` ns "now" against the ring's shared epoch — used by the
    /// consumer to stamp dequeue time for delivery-jitter measurement.
    #[must_use]
    pub fn now_ns(&self) -> u64 {
        self.ring.epoch.elapsed_ns()
    }

    /// Current number of buffered (not-yet-drained) frames.
    #[must_use]
    pub fn depth(&self) -> usize {
        let head = self.ring.head.load(Ordering::Acquire);
        let tail = self.ring.tail.load(Ordering::Relaxed);
        head.wrapping_sub(tail)
    }
}
