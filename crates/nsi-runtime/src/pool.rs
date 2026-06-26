//! A pre-allocated **loaned-message pool** for zero-copy frame delivery.
//!
//! The pool owns a fixed number of fixed-capacity byte slots, each paired with
//! an [`AcquisitionFrameHeader`](nsi_core::AcquisitionFrameHeader). A producer
//! *borrows* a free slot ([`MessagePool::borrow`]), fills the header and payload
//! in place, and *publishes* it; a consumer *takes* the published view and,
//! when done, *releases* the slot back to the free list. No allocation happens
//! after construction, so the publish/consume cycle is allocation-free.
//!
//! In v0 the free-list bookkeeping and the publish/take hand-off are stubbed:
//! the data model (slots, indices, the borrow/publish/take/release surface) is
//! complete and compiles, but the lock-free wiring to the [`ring`](crate::ring)
//! is deferred to the body of the methods marked `todo!()`.

use std::vec::Vec;

use nsi_core::frame::{AcquisitionFrame, AcquisitionFrameHeader};

/// A handle to a single pool slot index. Cheap, `Copy`, and only meaningful for
/// the pool that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotId(pub usize);

/// Errors from the loaned-message pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PoolError {
    /// No free slot was available to borrow.
    Exhausted,
    /// The requested payload exceeded the slot's fixed capacity.
    PayloadTooLarge {
        /// Bytes requested.
        requested: usize,
        /// Slot capacity in bytes.
        capacity: usize,
    },
    /// A [`SlotId`] did not belong to this pool or was already free.
    InvalidSlot,
}

impl core::fmt::Display for PoolError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PoolError::Exhausted => write!(f, "loaned-message pool exhausted"),
            PoolError::PayloadTooLarge {
                requested,
                capacity,
            } => write!(
                f,
                "payload {requested} B exceeds slot capacity {capacity} B"
            ),
            PoolError::InvalidSlot => write!(f, "slot id is invalid or already free"),
        }
    }
}

impl std::error::Error for PoolError {}

/// One pool slot: a pre-allocated header + a fixed-capacity payload buffer.
struct Slot {
    header: AcquisitionFrameHeader,
    /// Backing payload buffer; capacity is fixed at pool construction. The
    /// *valid* prefix length is tracked separately in [`Slot::payload_len`].
    buf: Vec<u8>,
    /// Number of valid bytes currently in `buf`.
    payload_len: usize,
}

/// A pre-allocated pool of frame slots.
///
/// Construct once with [`MessagePool::new`]; thereafter borrow/publish/take/
/// release without allocating. The pool is the single owner of the slot
/// storage; loans reference it back by [`SlotId`].
pub struct MessagePool {
    slots: Vec<Slot>,
    /// Stack of currently-free slot indices (LIFO for cache friendliness).
    free: Vec<usize>,
    /// Fixed per-slot payload capacity, in bytes.
    slot_capacity: usize,
}

impl MessagePool {
    /// Allocates a pool of `n_slots`, each with a `slot_capacity`-byte payload
    /// buffer. All allocation happens here.
    #[must_use]
    pub fn new(n_slots: usize, slot_capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(n_slots);
        let mut free = Vec::with_capacity(n_slots);
        for i in 0..n_slots {
            slots.push(Slot {
                header: AcquisitionFrameHeader::zeroed(),
                buf: std::vec![0u8; slot_capacity],
                payload_len: 0,
            });
            free.push(n_slots - 1 - i); // push so that index 0 is taken first
        }
        Self {
            slots,
            free,
            slot_capacity,
        }
    }

    /// Total number of slots in the pool.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Fixed per-slot payload capacity, in bytes.
    #[inline]
    #[must_use]
    pub fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    /// Number of currently-free slots.
    #[inline]
    #[must_use]
    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    /// Borrows a free slot for writing, returning a mutable [`Loan`].
    ///
    /// Returns [`PoolError::Exhausted`] if every slot is in flight.
    pub fn borrow(&mut self) -> Result<Loan<'_>, PoolError> {
        let idx = self.free.pop().ok_or(PoolError::Exhausted)?;
        let cap = self.slot_capacity;
        let slot = &mut self.slots[idx];
        slot.header = AcquisitionFrameHeader::zeroed();
        slot.payload_len = 0;
        Ok(Loan {
            id: SlotId(idx),
            header: &mut slot.header,
            buf: &mut slot.buf,
            payload_len: &mut slot.payload_len,
            capacity: cap,
        })
    }

    /// Publishes a filled loan into the runtime's delivery path.
    ///
    /// The header/payload have been written through the [`Loan`]; publishing
    /// hands the [`SlotId`] off to consumers (in the full runtime, by pushing
    /// it onto an SPSC [`ring`](crate::ring)). Returns the published `SlotId`.
    pub fn publish(&mut self, _loan: Loan<'_>) -> SlotId {
        // Deferred: enqueue the slot id onto the per-edge delivery ring and
        // mark it as "owned by the consumer". The borrow/release model and the
        // slot storage are complete; only the lock-free hand-off is stubbed.
        todo!("publish hands the slot id to the dispatch ring")
    }

    /// Borrows a read-only, zero-copy [`AcquisitionFrame`] view of a published
    /// slot for consumption.
    ///
    /// Returns [`PoolError::InvalidSlot`] if `id` is not a currently-published
    /// slot of this pool.
    pub fn take(&self, _id: SlotId) -> Result<AcquisitionFrame<'_>, PoolError> {
        // Deferred: validate that the slot is in the "published" state and
        // return a view borrowing its header + valid payload prefix. The view
        // type and length plumbing already exist on `Slot`.
        todo!("take returns a borrowed frame view of a published slot")
    }

    /// Releases a slot back to the free list once the consumer is done with it.
    ///
    /// Returns [`PoolError::InvalidSlot`] if `id` is out of range or already
    /// free.
    pub fn release(&mut self, id: SlotId) -> Result<(), PoolError> {
        if id.0 >= self.slots.len() || self.free.contains(&id.0) {
            return Err(PoolError::InvalidSlot);
        }
        self.slots[id.0].payload_len = 0;
        self.free.push(id.0);
        Ok(())
    }
}

/// A mutable loan of one pool slot. Fill the header and payload through it,
/// then hand it to [`MessagePool::publish`].
///
/// The loan borrows the pool mutably, so a slot cannot be double-borrowed.
pub struct Loan<'a> {
    id: SlotId,
    header: &'a mut AcquisitionFrameHeader,
    buf: &'a mut [u8],
    payload_len: &'a mut usize,
    capacity: usize,
}

impl<'a> Loan<'a> {
    /// The id of the borrowed slot.
    #[inline]
    #[must_use]
    pub fn id(&self) -> SlotId {
        self.id
    }

    /// Mutable access to the slot's frame header (fill it in place).
    #[inline]
    pub fn header_mut(&mut self) -> &mut AcquisitionFrameHeader {
        self.header
    }

    /// The fixed payload capacity of this slot, in bytes.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Copies `src` into the slot's payload buffer and records its length.
    ///
    /// Returns [`PoolError::PayloadTooLarge`] if `src` exceeds the slot
    /// capacity. This is the safe, copying path; an in-place fill API
    /// ([`Loan::payload_mut`]) avoids the copy on the true hot path.
    pub fn set_payload(&mut self, src: &[u8]) -> Result<(), PoolError> {
        if src.len() > self.capacity {
            return Err(PoolError::PayloadTooLarge {
                requested: src.len(),
                capacity: self.capacity,
            });
        }
        self.buf[..src.len()].copy_from_slice(src);
        *self.payload_len = src.len();
        Ok(())
    }

    /// Mutable access to the full payload buffer for in-place writes. After
    /// writing, call [`Loan::set_payload_len`] to record the valid length.
    #[inline]
    pub fn payload_mut(&mut self) -> &mut [u8] {
        self.buf
    }

    /// Records how many leading bytes of the payload buffer are valid.
    ///
    /// Returns [`PoolError::PayloadTooLarge`] if `len` exceeds the slot
    /// capacity.
    pub fn set_payload_len(&mut self, len: usize) -> Result<(), PoolError> {
        if len > self.capacity {
            return Err(PoolError::PayloadTooLarge {
                requested: len,
                capacity: self.capacity,
            });
        }
        *self.payload_len = len;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrow_release_cycle() {
        let mut pool = MessagePool::new(2, 128);
        assert_eq!(pool.capacity(), 2);
        assert_eq!(pool.free_count(), 2);

        let id = {
            let mut loan = pool.borrow().unwrap();
            loan.header_mut().n_channels = 4;
            loan.set_payload(&[1, 2, 3, 4]).unwrap();
            loan.id()
        };
        assert_eq!(pool.free_count(), 1);
        pool.release(id).unwrap();
        assert_eq!(pool.free_count(), 2);
    }

    #[test]
    fn exhaustion_is_reported() {
        let mut pool = MessagePool::new(1, 16);
        // The loan borrows the pool mutably; capture its id, then drop it so we
        // can probe exhaustion through a fresh borrow.
        let id = {
            let loan = pool.borrow().unwrap();
            loan.id()
        };
        // The slot is still in flight (not released), so the pool is exhausted.
        assert_eq!(pool.free_count(), 0);
        assert_eq!(pool.borrow().err(), Some(PoolError::Exhausted));
        pool.release(id).unwrap();
        assert!(pool.borrow().is_ok());
    }

    #[test]
    fn payload_capacity_enforced() {
        let mut pool = MessagePool::new(1, 4);
        let mut loan = pool.borrow().unwrap();
        assert!(matches!(
            loan.set_payload(&[0; 8]),
            Err(PoolError::PayloadTooLarge { .. })
        ));
        assert!(loan.set_payload(&[0; 4]).is_ok());
    }

    #[test]
    fn double_release_is_invalid() {
        let mut pool = MessagePool::new(1, 8);
        let id = pool.borrow().unwrap().id();
        pool.release(id).unwrap();
        assert_eq!(pool.release(id), Err(PoolError::InvalidSlot));
    }
}
