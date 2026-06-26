//! A lock-free single-producer / single-consumer (SPSC) ring buffer.
//!
//! This is the hot-path lane: one RT producer thread enqueues fixed-size
//! records (typically pre-filled frame slots or pool indices) and one consumer
//! thread dequeues them, with **no locks and no allocation** after
//! construction. Correctness rests on three things:
//!
//! 1. Exactly one producer and one consumer (enforced by the split handles
//!    [`RingProducer`] / [`RingConsumer`], which are `!Sync` and move-only).
//! 2. The head index is written only by the consumer, the tail only by the
//!    producer; each reads the other with `Acquire` and publishes with
//!    `Release`, giving the standard acquire/release handshake.
//! 3. Capacity is rounded up to a power of two so index wrap is a mask.
//!
//! The shared head/tail atomics live on **separate cache lines** ([`Padded`])
//! so the producer and consumer never contend on the same line (false sharing
//! would otherwise dominate the latency budget).

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::vec::Vec;

use crate::CACHE_LINE;

/// A value padded out to (at least) a full cache line and aligned to one, so
/// that two `Padded<T>` placed adjacently never share a line.
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct Padded<T>(pub T);

impl<T> core::ops::Deref for Padded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

const _: () = assert!(core::mem::align_of::<Padded<AtomicUsize>>() >= CACHE_LINE);

/// The shared ring storage. Owned jointly by the producer and consumer halves
/// via [`Arc`]; never touched directly by user code.
struct Shared<T> {
    /// Backing slots. `len()` is always a power of two (the capacity + 1 slack
    /// slot is folded into the rounding). Each cell is logically owned by the
    /// producer when empty and the consumer when full, arbitrated by the
    /// head/tail indices — never aliased mutably.
    slots: Vec<UnsafeCell<MaybeUninit<T>>>,
    /// Index mask (`len() - 1`); `len()` is a power of two.
    mask: usize,
    /// Next slot the consumer will read. Written only by the consumer.
    head: Padded<AtomicUsize>,
    /// Next slot the producer will write. Written only by the producer.
    tail: Padded<AtomicUsize>,
}

// SAFETY: `Shared<T>` is only ever accessed through the SPSC discipline of the
// `RingProducer`/`RingConsumer` halves: a given slot is exclusively owned by
// whichever side the head/tail handshake grants it to, so there is never
// concurrent aliasing of a `T`. Sharing across threads is therefore sound when
// `T: Send`.
unsafe impl<T: Send> Sync for Shared<T> {}
// SAFETY: same discipline; the `Arc<Shared<T>>` can move between threads.
unsafe impl<T: Send> Send for Shared<T> {}

/// The producing half of an SPSC ring. Move-only and **not** `Sync`: only one
/// thread may push at a time.
pub struct RingProducer<T> {
    shared: Arc<Shared<T>>,
    /// Producer-local cached copy of the tail (avoids re-reading our own atom).
    cached_tail: usize,
    /// Producer-local cached copy of the head (refreshed only when the ring
    /// looks full, to amortize the cross-thread `Acquire` load).
    cached_head: usize,
}

/// The consuming half of an SPSC ring. Move-only and **not** `Sync`: only one
/// thread may pop at a time.
pub struct RingConsumer<T> {
    shared: Arc<Shared<T>>,
    cached_head: usize,
    cached_tail: usize,
}

// The halves are `Send` (handed to their owning thread) but intentionally not
// `Sync` — there must be exactly one producer and one consumer.
unsafe impl<T: Send> Send for RingProducer<T> {}
unsafe impl<T: Send> Send for RingConsumer<T> {}

/// Creates an SPSC ring with capacity for at least `capacity` in-flight
/// records, returning the producer and consumer halves.
///
/// Storage is sized so that **at least `capacity` records fit** alongside the
/// one reserved empty slot used to disambiguate full from empty: the backing
/// length is `(capacity + 1)` rounded up to the next power of two (minimum 2).
/// The backing storage is allocated **once**, here; steady-state push/pop never
/// allocate.
#[must_use]
pub fn spsc<T>(capacity: usize) -> (RingProducer<T>, RingConsumer<T>) {
    // +1 for the always-empty slack slot (full/empty disambiguation), then
    // round up to a power of two so index wrap is a mask.
    let len = (capacity.max(1) + 1).next_power_of_two().max(2);
    let mut slots = Vec::with_capacity(len);
    slots.resize_with(len, || UnsafeCell::new(MaybeUninit::uninit()));

    let shared = Arc::new(Shared {
        slots,
        mask: len - 1,
        head: Padded(AtomicUsize::new(0)),
        tail: Padded(AtomicUsize::new(0)),
    });

    let producer = RingProducer {
        shared: Arc::clone(&shared),
        cached_tail: 0,
        cached_head: 0,
    };
    let consumer = RingConsumer {
        shared,
        cached_head: 0,
        cached_tail: 0,
    };
    (producer, consumer)
}

impl<T> RingProducer<T> {
    /// The ring's slot capacity (power of two).
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.shared.slots.len()
    }

    /// Attempts to push `value`. Returns `Err(value)` if the ring is full
    /// (the caller decides whether to drop, retry, or back-pressure — that
    /// policy lives in [`dispatch`](crate::dispatch), not here).
    ///
    /// Wait-free against a concurrent consumer.
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        let tail = self.cached_tail;
        let next = tail.wrapping_add(1);

        // Fast path: trust the cached head; only refresh on apparent fullness.
        if next.wrapping_sub(self.cached_head) > self.shared.mask {
            self.cached_head = self.shared.head.0.load(Ordering::Acquire);
            if next.wrapping_sub(self.cached_head) > self.shared.mask {
                return Err(value);
            }
        }

        let idx = tail & self.shared.mask;
        // SAFETY: the head/tail handshake guarantees this slot is currently
        // owned by the producer (it is in the empty region), so no consumer is
        // reading it. We hold `&mut self`, so no other producer exists.
        unsafe {
            (*self.shared.slots[idx].get()).write(value);
        }
        self.shared.tail.0.store(next, Ordering::Release);
        self.cached_tail = next;
        Ok(())
    }

    /// Number of records currently queued (a producer-side estimate; the true
    /// value can only shrink concurrently as the consumer drains).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.shared.tail.0.load(Ordering::Relaxed);
        let head = self.shared.head.0.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    /// Returns `true` if the ring is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> RingConsumer<T> {
    /// The ring's slot capacity (power of two).
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.shared.slots.len()
    }

    /// Attempts to pop the oldest record, or `None` if the ring is empty.
    ///
    /// Wait-free against a concurrent producer.
    pub fn try_pop(&mut self) -> Option<T> {
        let head = self.cached_head;

        if head == self.cached_tail {
            self.cached_tail = self.shared.tail.0.load(Ordering::Acquire);
            if head == self.cached_tail {
                return None;
            }
        }

        let idx = head & self.shared.mask;
        // SAFETY: the handshake guarantees this slot is in the full region, so
        // it was fully written by the producer (and that write was published
        // with `Release`, paired with our `Acquire` load of the tail). We hold
        // `&mut self`, so no other consumer exists; we move the value out and
        // then advance head, releasing the slot back to the producer.
        let value = unsafe { (*self.shared.slots[idx].get()).assume_init_read() };
        let next = head.wrapping_add(1);
        self.shared.head.0.store(next, Ordering::Release);
        self.cached_head = next;
        Some(value)
    }

    /// Number of records currently available to pop (a consumer-side estimate;
    /// the true value can only grow concurrently as the producer pushes).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.shared.tail.0.load(Ordering::Acquire);
        let head = self.shared.head.0.load(Ordering::Relaxed);
        tail.wrapping_sub(head)
    }

    /// Returns `true` if the ring is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        // Drop any records still in the [head, tail) region. After both halves
        // are gone we are the sole owner, so plain loads are fine.
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Relaxed);
        let mut i = head;
        while i != tail {
            let idx = i & self.mask;
            // SAFETY: every slot in [head, tail) was written by the producer
            // and not yet consumed, so it is initialized; we own everything now.
            unsafe {
                (*self.slots[idx].get()).assume_init_drop();
            }
            i = i.wrapping_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_pop_fifo_order() {
        let (mut p, mut c) = spsc::<u32>(4);
        assert!(c.try_pop().is_none());
        // spsc(4) guarantees at least 4 usable slots.
        for i in 0..4 {
            assert!(p.try_push(i).is_ok());
        }
        let mut got = Vec::new();
        while let Some(v) = c.try_pop() {
            got.push(v);
        }
        assert_eq!(got.first(), Some(&0));
        assert!(got.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn full_returns_err_and_drains() {
        let (mut p, mut c) = spsc::<u8>(2);
        // Fill until full.
        let mut pushed = 0u8;
        while p.try_push(pushed).is_ok() {
            pushed += 1;
            if pushed > 16 {
                break;
            }
        }
        assert!(p.try_push(99).is_err());
        // Drain one, then we can push again.
        assert!(c.try_pop().is_some());
        assert!(p.try_push(99).is_ok());
    }

    #[test]
    fn spsc_across_threads() {
        let (mut p, mut c) = spsc::<usize>(64);
        let n = 10_000usize;
        let producer = std::thread::spawn(move || {
            for i in 0..n {
                while p.try_push(i).is_err() {
                    std::thread::yield_now();
                }
            }
        });
        let mut next = 0usize;
        while next < n {
            match c.try_pop() {
                Some(v) => {
                    assert_eq!(v, next);
                    next += 1;
                }
                None => std::thread::yield_now(),
            }
        }
        producer.join().unwrap();
        assert_eq!(next, n);
    }

    #[test]
    fn drop_runs_for_live_records() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc as StdArc;
        struct Counted(StdArc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let counter = StdArc::new(AtomicUsize::new(0));
        {
            let (mut p, _c) = spsc::<Counted>(8);
            p.try_push(Counted(StdArc::clone(&counter))).ok();
            p.try_push(Counted(StdArc::clone(&counter))).ok();
        }
        assert_eq!(counter.load(Ordering::SeqCst), 2);
    }
}
