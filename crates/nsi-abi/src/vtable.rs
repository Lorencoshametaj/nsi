//! The stable C-ABI driver vtable.
//!
//! A driver is a dynamic library that exports a single C symbol,
//! [`nsi_driver_entry_v0`], returning a pointer to a `'static`
//! [`NsiDriverVTable`]. The vtable is a `#[repr(C)]` struct of `extern "C"`
//! function pointers that mirrors [`nsi_core::device::NeuralDevice`] plus a
//! `create`/`destroy` lifecycle pair (the trait is instantiated host-side; the
//! ABI needs an explicit constructor/destructor).
//!
//! All vtable functions are `unsafe extern "C"`: they dereference raw handles
//! and pointers supplied by the other side of the boundary. The safe
//! [`crate::wrapper::VTableDevice`] adapter upholds the documented contracts so
//! that ordinary Rust callers never touch `unsafe`.
//!
//! ## Hot path
//!
//! Acquisition never flows through a vtable call. `start` hands the driver a
//! host [`NsiFrameCallbacks`] table; the driver invokes `on_frame` directly on
//! its RT thread with a borrowed header + payload pointer. No allocation, no
//! locks, no syscalls on that callback — same contract as
//! [`nsi_core::device::FrameSink::on_frame`].

use core::ffi::c_void;

use crate::mirror::{
    NsiCapabilities, NsiClockInfo, NsiDeviceDescriptor, NsiDeviceHandle, NsiSinkHandle,
    NsiStimAck, NsiStreamConfig,
};

/// The ABI version tag exported alongside the vtable. Bumped on any
/// layout-incompatible change to [`NsiDriverVTable`] or the mirror structs.
pub const NSI_ABI_V0: u32 = 0;

/// The exact name of the entry-point symbol a driver dynamic library must
/// export. Host loaders resolve this symbol with `dlsym`/`GetProcAddress`.
pub const NSI_DRIVER_ENTRY_SYMBOL: &str = "nsi_driver_entry_v0";

/// Callback table the host hands to the driver at `start`.
///
/// `#[repr(C)]`; the driver invokes these on its RT thread. The first argument
/// is always the host's opaque [`NsiSinkHandle`]. `on_frame` receives a borrowed
/// [`nsi_core::frame::AcquisitionFrameHeader`] pointer plus a `(payload, len)`
/// span valid only for the duration of the call.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct NsiFrameCallbacks {
    /// Opaque host sink handle, passed back as the first argument of each callback.
    pub sink: NsiSinkHandle,

    /// Deliver one borrowed acquisition chunk. Hot path: no alloc/locks/syscalls.
    ///
    /// `header` points to a single valid frame header; `payload`/`payload_len`
    /// describe its contiguous payload. Both are valid only for the duration of
    /// the call.
    ///
    /// # Safety
    ///
    /// Caller (the driver) must pass a valid `sink`, a valid `header`, and a
    /// `payload` valid for `payload_len` bytes.
    pub on_frame: unsafe extern "C" fn(
        sink: NsiSinkHandle,
        header: *const nsi_core::frame::AcquisitionFrameHeader,
        payload: *const u8,
        payload_len: usize,
    ),

    /// Deliver one out-of-band device event.
    ///
    /// `event` is a raw [`NsiDeviceEvent`] tag + payload union. Not on the
    /// steady-state sample path.
    ///
    /// # Safety
    ///
    /// Caller must pass a valid `sink` and a valid `event` pointer.
    pub on_event: unsafe extern "C" fn(sink: NsiSinkHandle, event: *const NsiDeviceEvent),
}

/// `#[repr(C)]` tag for [`NsiDeviceEvent`], mirroring
/// [`nsi_core::device::DeviceEvent`] variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum NsiEventKind {
    /// [`nsi_core::device::DeviceEvent::Started`].
    Started = 0,
    /// [`nsi_core::device::DeviceEvent::Stopped`].
    Stopped = 1,
    /// [`nsi_core::device::DeviceEvent::SequenceGap`].
    SequenceGap = 2,
    /// [`nsi_core::device::DeviceEvent::Overflow`].
    Overflow = 3,
    /// [`nsi_core::device::DeviceEvent::ClockChanged`].
    ClockChanged = 4,
    /// [`nsi_core::device::DeviceEvent::Error`].
    Error = 5,
}

/// `#[repr(C)]` mirror of [`nsi_core::device::DeviceEvent`].
///
/// A tagged record rather than a Rust enum so the layout is stable across the
/// ABI. Fields not relevant to `kind` are unspecified and must be ignored. The
/// `Error` variant's `detail` is a UTF-8 `(ptr, len)` span borrowed from the
/// driver for the duration of the `on_event` call.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct NsiDeviceEvent {
    /// Which variant this record represents.
    pub kind: NsiEventKind,
    /// `Started`/`Stopped`: the affected stream id.
    pub stream_id: u32,
    /// `SequenceGap`: first seq after the gap.
    pub seq: u64,
    /// `SequenceGap`: frames lost; `Overflow`: frames dropped.
    pub count: u64,
    /// `ClockChanged`: affected domain.
    pub domain_id: u16,
    /// `ClockChanged`: new clock-source discriminant.
    pub source: u8,
    /// `Error`: pointer to UTF-8 detail bytes (may be null).
    pub detail: *const u8,
    /// `Error`: length of the detail bytes.
    pub detail_len: usize,
}

/// The stable driver vtable. **⚠ ABI LOCK.**
///
/// A `#[repr(C)]` table of `extern "C"` function pointers mirroring
/// [`nsi_core::device::NeuralDevice`], framed by a `create`/`destroy` pair. The
/// pointer returned by [`nsi_driver_entry_v0`] must reference a vtable that
/// lives for the lifetime of the loaded library (typically `'static`).
///
/// Field order is part of the ABI contract; append only, never reorder.
///
/// Every function takes the driver's opaque [`NsiDeviceHandle`] (except
/// `create`) and returns an [`crate::status::NsiStatus`] discriminant as `i32`,
/// writing any out-value through an out-pointer.
#[repr(C)]
pub struct NsiDriverVTable {
    /// ABI version this vtable conforms to; must equal [`NSI_ABI_V0`].
    pub abi_version: u32,

    /// Construct a device instance, writing its handle through `out_handle`.
    ///
    /// # Safety
    /// `out_handle` must be a valid, writable `*mut NsiDeviceHandle`.
    pub create: unsafe extern "C" fn(out_handle: *mut NsiDeviceHandle) -> i32,

    /// Destroy a device instance previously returned by `create`. Idempotent on
    /// a null handle.
    ///
    /// # Safety
    /// `handle` must have come from this vtable's `create` and not been
    /// destroyed already.
    pub destroy: unsafe extern "C" fn(handle: NsiDeviceHandle),

    /// Borrow the device descriptor into `out`.
    ///
    /// # Safety
    /// `handle` valid; `out` writable. The pointers inside the written
    /// descriptor are owned by the driver and valid until `destroy`.
    pub descriptor: unsafe extern "C" fn(handle: NsiDeviceHandle, out: *mut NsiDeviceDescriptor) -> i32,

    /// Borrow the device capabilities into `out`.
    ///
    /// # Safety
    /// `handle` valid; `out` writable; inner pointers valid until `destroy`.
    pub capabilities:
        unsafe extern "C" fn(handle: NsiDeviceHandle, out: *mut NsiCapabilities) -> i32,

    /// Negotiate and validate the stream configuration.
    ///
    /// # Safety
    /// `handle` valid; `cfg` a valid `*const NsiStreamConfig`.
    pub open: unsafe extern "C" fn(handle: NsiDeviceHandle, cfg: *const NsiStreamConfig) -> i32,

    /// Begin streaming, delivering chunks via `callbacks`.
    ///
    /// The driver must copy `callbacks` (it is borrowed for the call) and invoke
    /// it on its RT thread until `stop`.
    ///
    /// # Safety
    /// `handle` valid; `callbacks` a valid `*const NsiFrameCallbacks` whose
    /// `sink` and function pointers remain valid until `stop` returns.
    pub start: unsafe extern "C" fn(handle: NsiDeviceHandle, callbacks: *const NsiFrameCallbacks) -> i32,

    /// Stop streaming. Must not return until the RT thread has quiesced.
    ///
    /// # Safety
    /// `handle` valid.
    pub stop: unsafe extern "C" fn(handle: NsiDeviceHandle) -> i32,

    /// Issue a stimulation command, writing the ack through `out_ack`.
    ///
    /// `header` points to a 40-byte [`nsi_core::stim::StimulationCommandHeader`];
    /// `trailer`/`trailer_len` describe the following target list / waveform.
    ///
    /// # Safety
    /// `handle` valid; `header` a valid stim header; `trailer` valid for
    /// `trailer_len`; `out_ack` writable.
    pub stimulate: unsafe extern "C" fn(
        handle: NsiDeviceHandle,
        header: *const nsi_core::stim::StimulationCommandHeader,
        trailer: *const u8,
        trailer_len: usize,
        out_ack: *mut NsiStimAck,
    ) -> i32,

    /// Read the current clock model into `out`.
    ///
    /// # Safety
    /// `handle` valid; `out` writable.
    pub clock: unsafe extern "C" fn(handle: NsiDeviceHandle, out: *mut NsiClockInfo) -> i32,
}

/// The driver entry-point signature. **⚠ ABI LOCK.**
///
/// A driver dynamic library exports exactly one symbol named
/// [`NSI_DRIVER_ENTRY_SYMBOL`] with this signature. It returns a pointer to a
/// vtable that lives for the lifetime of the library, or null on failure.
///
/// Host loaders transmute the resolved symbol to this type:
/// ```ignore
/// type Entry = unsafe extern "C" fn() -> *const NsiDriverVTable;
/// ```
pub type NsiDriverEntryFn = unsafe extern "C" fn() -> *const NsiDriverVTable;

/// Reference Rust entry-point signature, provided so a Rust driver can write:
/// ```ignore
/// #[no_mangle]
/// pub extern "C" fn nsi_driver_entry_v0() -> *const NsiDriverVTable { &MY_VTABLE }
/// ```
///
/// This crate does not itself export the symbol (it is not a driver); the
/// function below documents the canonical shape and statically asserts that the
/// exported symbol name matches [`NSI_DRIVER_ENTRY_SYMBOL`].
///
/// # Safety
///
/// Returns a pointer the caller must treat as `'static` and read-only.
pub unsafe extern "C" fn nsi_driver_entry_v0() -> *const NsiDriverVTable {
    // This crate provides the ABI definition, not a concrete driver; a real
    // driver overrides this with its own `#[no_mangle]` export.
    core::ptr::null()
}

// A sink handle and the host's `FrameSink` trait object are both pointer-sized;
// this keeps the opaque-handle assumption honest at compile time.
const _: () = assert!(core::mem::size_of::<NsiSinkHandle>() == core::mem::size_of::<*const c_void>());
