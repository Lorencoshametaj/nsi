//! Frame-sink **fan-out** dispatch.
//!
//! A single RT producer often feeds several consumers (a recorder, a live
//! display, a closed-loop controller). [`FanOut`] holds a set of edges, each
//! pairing a [`FrameSink`] with its own per-edge [`OverflowPolicy`], and
//! delivers each borrowed [`AcquisitionFrame`] / [`DeviceEvent`] to every edge.
//!
//! The dispatch itself does **no allocation and takes no locks**: it iterates a
//! pre-built slice of edges and calls each sink's `on_frame`. The per-edge
//! overflow accounting (drop-with-gap vs. back-pressure) is tracked here; the
//! actual queue wiring lives behind each edge's [`ring`](crate::ring) and is
//! stubbed in v0.
//!
//! [`FrameSink`]: nsi_core::FrameSink
//! [`OverflowPolicy`]: nsi_core::OverflowPolicy

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::vec::Vec;

use nsi_core::device::{DeviceEvent, FrameSink, OverflowPolicy};
use nsi_core::frame::AcquisitionFrame;

/// One fan-out edge: a sink plus the policy and counters for its lane.
struct Edge {
    sink: Arc<dyn FrameSink>,
    policy: OverflowPolicy,
    /// Frames dropped on this edge under [`OverflowPolicy::DropWithGap`].
    dropped: AtomicU64,
    /// Frames successfully delivered on this edge.
    delivered: AtomicU64,
}

/// A snapshot of one edge's delivery counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeStats {
    /// The edge's overflow policy.
    pub policy: OverflowPolicy,
    /// Frames delivered to the sink so far.
    pub delivered: u64,
    /// Frames dropped (drop-with-gap edges only).
    pub dropped: u64,
}

/// A frame-sink fan-out dispatcher.
///
/// Build it with [`FanOut::new`], add edges with [`FanOut::add_sink`], then
/// call [`FanOut::dispatch_frame`] / [`FanOut::dispatch_event`] on the RT
/// thread. `Sync` is required of every sink (the RT thread shares it).
#[derive(Default)]
pub struct FanOut {
    edges: Vec<Edge>,
}

impl FanOut {
    /// Creates a fan-out with no edges.
    #[must_use]
    pub fn new() -> Self {
        Self { edges: Vec::new() }
    }

    /// Adds a sink edge with the given per-edge overflow policy, returning its
    /// edge index. Call during setup, never on the hot path.
    pub fn add_sink(&mut self, sink: Arc<dyn FrameSink>, policy: OverflowPolicy) -> usize {
        let idx = self.edges.len();
        self.edges.push(Edge {
            sink,
            policy,
            dropped: AtomicU64::new(0),
            delivered: AtomicU64::new(0),
        });
        idx
    }

    /// Number of registered edges.
    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Fans one borrowed frame out to every edge.
    ///
    /// Hot path: no allocation, no locks. Each edge's `on_frame` is invoked
    /// with the same borrowed view; the delivered counter is bumped per edge.
    pub fn dispatch_frame(&self, frame: &AcquisitionFrame<'_>) {
        for edge in &self.edges {
            // In the full runtime each edge owns a bounded ring; on overflow we
            // either drop-with-gap (bump `dropped`, set GAP_BEFORE on the next
            // delivered frame) or back-pressure. v0 delivers directly and the
            // hook for that policy decision is `dispatch_with_policy`.
            edge.sink.on_frame(frame);
            edge.delivered.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Fans one out-of-band event out to every edge.
    pub fn dispatch_event(&self, event: &DeviceEvent) {
        for edge in &self.edges {
            edge.sink.on_event(event);
        }
    }

    /// Returns a counter snapshot for `edge_index`, or `None` if out of range.
    #[must_use]
    pub fn stats(&self, edge_index: usize) -> Option<EdgeStats> {
        self.edges.get(edge_index).map(|e| EdgeStats {
            policy: e.policy,
            delivered: e.delivered.load(Ordering::Relaxed),
            dropped: e.dropped.load(Ordering::Relaxed),
        })
    }

    /// Records that `n` frames were dropped on `edge_index` (drop-with-gap).
    ///
    /// Invoked by the per-edge lane when its ring overflows; the next delivered
    /// frame on that edge carries `flags.GAP_BEFORE`. Returns `false` if the
    /// edge index is out of range or the edge is not a drop-with-gap edge.
    pub fn note_dropped(&self, _edge_index: usize, _n: u64) -> bool {
        // Deferred: this is the policy bookkeeping that bridges a per-edge ring
        // overflow to the GAP_BEFORE flag on the subsequent frame. The counters
        // and policy tag are in place; the gap-flag latch is stubbed.
        todo!("drop-with-gap accounting feeds the GAP_BEFORE latch")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicUsize;
    use nsi_core::frame::{AcquisitionFrameHeader, Dtype, FrameKind};

    #[derive(Default)]
    struct CountingSink {
        frames: AtomicUsize,
        events: AtomicUsize,
    }

    impl FrameSink for CountingSink {
        fn on_frame(&self, _frame: &AcquisitionFrame<'_>) {
            self.frames.fetch_add(1, Ordering::Relaxed);
        }
        fn on_event(&self, _event: &DeviceEvent) {
            self.events.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn empty_frame_header() -> AcquisitionFrameHeader {
        let mut h = AcquisitionFrameHeader::zeroed();
        h.frame_kind = FrameKind::Acquisition as u8;
        h.dtype = Dtype::I16 as u8;
        h.n_channels = 0;
        h.n_samples = 0;
        h
    }

    #[test]
    fn fans_out_to_all_edges() {
        let a = Arc::new(CountingSink::default());
        let b = Arc::new(CountingSink::default());
        let mut fan = FanOut::new();
        fan.add_sink(a.clone(), OverflowPolicy::DropWithGap);
        fan.add_sink(b.clone(), OverflowPolicy::BackPressure);
        assert_eq!(fan.edge_count(), 2);

        let header = empty_frame_header();
        let payload: [u8; 0] = [];
        let frame = AcquisitionFrame::new(&header, &payload).unwrap();

        fan.dispatch_frame(&frame);
        fan.dispatch_frame(&frame);
        fan.dispatch_event(&DeviceEvent::Stopped { stream_id: 1 });

        assert_eq!(a.frames.load(Ordering::Relaxed), 2);
        assert_eq!(b.frames.load(Ordering::Relaxed), 2);
        assert_eq!(a.events.load(Ordering::Relaxed), 1);

        let s = fan.stats(0).unwrap();
        assert_eq!(s.delivered, 2);
        assert_eq!(s.policy, OverflowPolicy::DropWithGap);
        assert!(fan.stats(2).is_none());
    }
}
