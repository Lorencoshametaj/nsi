//! A process-global counting allocator for hot-path allocation accounting.
//!
//! The NSI contract is emphatic: [`FrameSink::on_frame`](nsi_core::FrameSink::on_frame)
//! must perform **no allocation**. This module wraps the system allocator with
//! atomic counters so the harness can assert that claim empirically: snapshot
//! the counters around the steady-state window and confirm the delta on the RT
//! thread is zero.
//!
//! To activate, the binary installs [`CountingAlloc`] as the
//! `#[global_allocator]` (see `main.rs`). If it is *not* installed, the counters
//! simply stay at zero and [`Snapshot::delta`] reports no activity — the harness
//! still runs, it just cannot prove the zero-alloc property.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

/// Number of `alloc`/`alloc_zeroed` calls observed process-wide.
static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
/// Number of `dealloc` calls observed process-wide.
static FREE_CALLS: AtomicU64 = AtomicU64::new(0);
/// Total bytes requested via `alloc`/`alloc_zeroed`.
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
/// Number of `realloc` calls observed process-wide.
static REALLOC_CALLS: AtomicU64 = AtomicU64::new(0);

/// A `#[global_allocator]`-installable wrapper around [`System`] that counts
/// allocation activity.
///
/// All accounting uses `Relaxed` ordering: the counters are statistics, not
/// synchronization, and the harness only reads them at quiescent points.
pub struct CountingAlloc;

// SAFETY: every method forwards directly to the `System` allocator, which is a
// sound `GlobalAlloc`. The counter updates are plain atomic stores with no
// bearing on memory safety, so the forwarded calls preserve all of `System`'s
// invariants (valid pointers, matching layouts).
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: forwarding an unmodified, caller-provided layout to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        FREE_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `ptr`/`layout` come from a prior `System` allocation per the
        // GlobalAlloc contract; forwarding them unchanged is sound.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: forwarding an unmodified, caller-provided layout to System.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        // SAFETY: `ptr`/`layout` come from a prior `System` allocation and
        // `new_size` is the caller's request; forwarding is sound.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// A point-in-time snapshot of the global allocation counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Snapshot {
    /// Cumulative `alloc` + `alloc_zeroed` call count.
    pub alloc_calls: u64,
    /// Cumulative `dealloc` call count.
    pub free_calls: u64,
    /// Cumulative `realloc` call count.
    pub realloc_calls: u64,
    /// Cumulative bytes requested.
    pub alloc_bytes: u64,
}

impl Snapshot {
    /// Reads the current global counters.
    #[must_use]
    pub fn capture() -> Self {
        Self {
            alloc_calls: ALLOC_CALLS.load(Ordering::Relaxed),
            free_calls: FREE_CALLS.load(Ordering::Relaxed),
            realloc_calls: REALLOC_CALLS.load(Ordering::Relaxed),
            alloc_bytes: ALLOC_BYTES.load(Ordering::Relaxed),
        }
    }

    /// The per-field difference `self - earlier` (saturating at zero).
    #[must_use]
    pub fn delta(&self, earlier: &Snapshot) -> Snapshot {
        Snapshot {
            alloc_calls: self.alloc_calls.saturating_sub(earlier.alloc_calls),
            free_calls: self.free_calls.saturating_sub(earlier.free_calls),
            realloc_calls: self.realloc_calls.saturating_sub(earlier.realloc_calls),
            alloc_bytes: self.alloc_bytes.saturating_sub(earlier.alloc_bytes),
        }
    }

    /// `true` if no allocation activity occurred in this (delta) snapshot.
    #[must_use]
    pub fn is_quiescent(&self) -> bool {
        self.alloc_calls == 0 && self.free_calls == 0 && self.realloc_calls == 0
    }
}
