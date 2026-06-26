//! Zero-allocation hot-path verification.
//!
//! The NSI hot path ([`nsi_core::FrameSink::on_frame`]) must perform **no heap
//! traffic**: no `alloc`, no `realloc`, no `dealloc`. We prove this empirically
//! with a thin counting global allocator that forwards every request to the
//! platform [`System`](std::alloc::System) allocator while bumping counters.
//!
//! The allocator is gated behind the `track-alloc` cargo feature so the custom
//! `#[global_allocator]` is installed only in instrumented test builds and never
//! in a production link of this crate.
//!
//! ## Thread scoping (why the counters are thread-local)
//!
//! A `#[global_allocator]` observes allocations from **every** thread in the
//! process. Cargo runs integration tests on a parallel thread pool, so a
//! process-global counter would be polluted by unrelated tests allocating
//! concurrently, making the zero-allocation check flaky. The counters are
//! therefore **thread-local**: each thread tallies only its own heap traffic,
//! and a measurement reads the counters of the thread running the hot path. The
//! thread-locals use a `const` initializer, which is allocation-free on first
//! access — essential, since they are touched from inside the allocator itself
//! and must not recurse.
//!
//! ## Usage
//!
//! ```ignore
//! use nsi_conformance::alloc_guard::{install, assert_no_alloc};
//! install(); // idempotent; resets this thread's counters
//!
//! let outcome = assert_no_alloc(|| {
//!     sink.on_frame(&frame); // hot path under test
//! });
//! outcome.assert_pass();
//! ```

use crate::report::{CheckOutcome, Violation};
use core::cell::Cell;
use std::thread::LocalKey;

thread_local! {
    /// Per-thread `alloc` call count. `const` init => allocation-free.
    static TL_ALLOC: Cell<u64> = const { Cell::new(0) };
    /// Per-thread `dealloc` call count.
    static TL_DEALLOC: Cell<u64> = const { Cell::new(0) };
    /// Per-thread `realloc` call count.
    static TL_REALLOC: Cell<u64> = const { Cell::new(0) };
    /// Per-thread total bytes requested via `alloc`/`realloc`.
    static TL_BYTES: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn tl_get(key: &'static LocalKey<Cell<u64>>) -> u64 {
    // `try_with` so a read during TLS teardown is a benign 0, never a panic.
    key.try_with(Cell::get).unwrap_or(0)
}

// Only the counting allocator (gated on `track-alloc`) bumps the counters.
#[cfg(feature = "track-alloc")]
#[inline]
fn tl_add(key: &'static LocalKey<Cell<u64>>, n: u64) {
    // Ignore failures during TLS teardown; `Cell` ops never allocate.
    let _ = key.try_with(|c| c.set(c.get().wrapping_add(n)));
}

#[inline]
fn tl_zero(key: &'static LocalKey<Cell<u64>>) {
    let _ = key.try_with(|c| c.set(0));
}

/// A snapshot of the calling thread's heap-operation counters at one instant.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocStats {
    /// Number of `alloc` calls observed on this thread.
    pub alloc_calls: u64,
    /// Number of `dealloc` calls observed on this thread.
    pub dealloc_calls: u64,
    /// Number of `realloc` calls observed on this thread.
    pub realloc_calls: u64,
    /// Total bytes requested via `alloc`/`realloc` on this thread.
    pub bytes_allocated: u64,
}

impl AllocStats {
    /// Reads the current thread's counters.
    #[must_use]
    pub fn now() -> Self {
        Self {
            alloc_calls: tl_get(&TL_ALLOC),
            dealloc_calls: tl_get(&TL_DEALLOC),
            realloc_calls: tl_get(&TL_REALLOC),
            bytes_allocated: tl_get(&TL_BYTES),
        }
    }

    /// The delta `self - earlier`, saturating at zero.
    #[must_use]
    pub fn since(self, earlier: AllocStats) -> AllocStats {
        AllocStats {
            alloc_calls: self.alloc_calls.saturating_sub(earlier.alloc_calls),
            dealloc_calls: self.dealloc_calls.saturating_sub(earlier.dealloc_calls),
            realloc_calls: self.realloc_calls.saturating_sub(earlier.realloc_calls),
            bytes_allocated: self.bytes_allocated.saturating_sub(earlier.bytes_allocated),
        }
    }

    /// `true` if no heap operation of any kind occurred.
    #[must_use]
    pub fn is_quiet(self) -> bool {
        self.alloc_calls == 0
            && self.dealloc_calls == 0
            && self.realloc_calls == 0
            && self.bytes_allocated == 0
    }
}

/// Installs the counting allocator instrumentation.
///
/// Idempotent and cheap. When `track-alloc` is enabled the counting allocator
/// is the registered `#[global_allocator]` already; this call merely resets the
/// calling thread's counters so a fresh measurement window starts clean. When
/// the feature is absent it is a no-op and the [`assert_no_alloc`] family cannot
/// actually observe allocations (callers should require the feature for those
/// checks — see the `required-features` gate on the `conformance` test target).
pub fn install() {
    reset();
}

/// Zeroes the calling thread's counters, beginning a new measurement window.
pub fn reset() {
    tl_zero(&TL_ALLOC);
    tl_zero(&TL_DEALLOC);
    tl_zero(&TL_REALLOC);
    tl_zero(&TL_BYTES);
}

/// Runs `body` and returns a [`CheckOutcome`] that fails if any heap operation
/// occurred during it (on the calling thread).
///
/// The window is the span of `body`; the returned [`AllocStats`] delta is folded
/// into the violation detail so a failing run names the exact op counts.
pub fn assert_no_alloc<R>(body: impl FnOnce() -> R) -> CheckOutcome {
    let (outcome, _r) = measure_no_alloc(body);
    outcome
}

/// Like [`assert_no_alloc`] but also returns the closure's value.
pub fn measure_no_alloc<R>(body: impl FnOnce() -> R) -> (CheckOutcome, R) {
    let before = AllocStats::now();
    let r = body();
    let delta = AllocStats::now().since(before);

    let outcome = if delta.is_quiet() {
        CheckOutcome::pass()
    } else {
        CheckOutcome::pass().with(Violation::new(
            "hotpath.zero_alloc",
            format!(
                "hot path allocated: {} alloc, {} realloc, {} dealloc, {} bytes",
                delta.alloc_calls, delta.realloc_calls, delta.dealloc_calls, delta.bytes_allocated
            ),
        ))
    };
    (outcome, r)
}

// ---------------------------------------------------------------------------
// The counting global allocator (only compiled & installed under `track-alloc`).
// ---------------------------------------------------------------------------

#[cfg(feature = "track-alloc")]
mod counting {
    use super::{tl_add, TL_ALLOC, TL_BYTES, TL_DEALLOC, TL_REALLOC};
    use std::alloc::{GlobalAlloc, Layout, System};

    /// A pass-through allocator that counts every heap operation on the thread
    /// that performs it.
    pub struct CountingAllocator;

    // SAFETY: `CountingAllocator` forwards every operation verbatim to the
    // platform `System` allocator, only bumping `const`-initialized
    // (allocation-free) thread-local counters around it. It adds no layout
    // transformation and returns exactly the pointers `System` returns, so it
    // upholds the `GlobalAlloc` contract iff `System` does. The counter bumps
    // cannot recurse into the allocator because `const` thread-locals do not
    // allocate on access.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            tl_add(&TL_ALLOC, 1);
            tl_add(&TL_BYTES, layout.size() as u64);
            // SAFETY: forwarding an unchanged, valid `Layout` to `System`.
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            tl_add(&TL_DEALLOC, 1);
            // SAFETY: `ptr`/`layout` came from this allocator (hence `System`).
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            tl_add(&TL_REALLOC, 1);
            tl_add(&TL_BYTES, new_size as u64);
            // SAFETY: `ptr`/`layout` originate from this allocator; `new_size`
            // is forwarded unchanged.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static GLOBAL: CountingAllocator = CountingAllocator;
}
