//! Safe Rust adapter: a loaded [`NsiDriverVTable`] as a `dyn NeuralDevice`.
//!
//! [`VTableDevice`] owns an opaque driver handle and a `'static` vtable pointer,
//! and implements [`nsi_core::device::NeuralDevice`] by marshalling each call
//! across the C boundary. The unsafe ABI contracts (see [`crate::vtable`]) are
//! upheld here, so ordinary callers never write `unsafe`.
//!
//! Marshalling cost is paid **off** the hot path: `descriptor` and
//! `capabilities` are materialised into owned core types once at construction;
//! the acquisition stream itself never crosses a vtable call (it rides the
//! [`NsiFrameCallbacks`] table installed at `start`).

use std::sync::Arc;

use nsi_core::clock::ClockInfo;
use nsi_core::device::{
    Capabilities, DeviceDescriptor, DeviceEvent, FrameSink, NeuralDevice, StreamConfig,
};
use nsi_core::error::{NsiError, Result};
use nsi_core::frame::AcquisitionFrame;
use nsi_core::stim::{StimAck, StimulationCommand};

use crate::convert::status_to_result;
use crate::marshal;
use crate::mirror::{NsiClockInfo, NsiDeviceDescriptor, NsiDeviceHandle, NsiStimAck};
use crate::status::status_from_raw;
use crate::vtable::{NsiDriverVTable, NsiFrameCallbacks, NSI_ABI_V0};

/// A safe owner of a C-ABI driver instance, exposed as a [`NeuralDevice`].
///
/// Construct with [`VTableDevice::from_vtable`] after resolving a driver's
/// [`crate::vtable::nsi_driver_entry_v0`] symbol. Dropping it calls the vtable's
/// `destroy`.
pub struct VTableDevice {
    /// The driver vtable; `'static` for the lifetime of the loaded library.
    vtable: &'static NsiDriverVTable,
    /// The opaque driver-owned instance handle.
    handle: NsiDeviceHandle,
    /// Descriptor materialised once at construction (owned, off the hot path).
    descriptor: DeviceDescriptor,
    /// Capabilities materialised once at construction.
    capabilities: Capabilities,
    /// Keeps the installed callback trampoline state alive across `start`/`stop`.
    active_sink: Option<Arc<SinkBridge>>,
}

// SAFETY: `VTableDevice` only invokes the vtable from `&mut self` control-thread
// methods; the driver contract requires `NeuralDevice: Send`. The raw handle is
// an opaque owned token. We do not implement `Sync` (matching `NeuralDevice`,
// which is only `Send`).
unsafe impl Send for VTableDevice {}

impl VTableDevice {
    /// Adopts a loaded driver vtable, constructing one device instance.
    ///
    /// Calls the vtable's `create`, then snapshots `descriptor`/`capabilities`
    /// into owned core types. Fails with [`NsiError::VersionMismatch`] if the
    /// vtable's `abi_version` is not [`NSI_ABI_V0`], and [`NsiError::Io`] if the
    /// driver returns a null handle.
    ///
    /// # Safety
    ///
    /// `vtable` must point to a valid, fully-populated [`NsiDriverVTable`] that
    /// lives for `'static` (e.g. a symbol resolved from a dynamic library kept
    /// loaded for the program's lifetime), and whose function pointers honour
    /// the contracts documented in [`crate::vtable`].
    pub unsafe fn from_vtable(vtable: &'static NsiDriverVTable) -> Result<Self> {
        if vtable.abi_version != NSI_ABI_V0 {
            return Err(NsiError::VersionMismatch {
                required: nsi_core::version::Version::CORE_V0,
                offered: nsi_core::version::Version::CORE_V0,
            });
        }

        // Create the instance.
        let mut handle: NsiDeviceHandle = core::ptr::null_mut();
        // SAFETY: `out_handle` is a valid writable pointer per the create contract.
        let st = unsafe { (vtable.create)(&mut handle) };
        status_to_result(status_from_raw(st))?;
        if handle.is_null() {
            return Err(NsiError::Io("driver create returned a null handle"));
        }

        // Snapshot descriptor + capabilities into owned core types (once).
        // SAFETY: handle is valid; the out-structs are stack-local and writable;
        // inner pointers stay valid until `destroy` (so copying now is sound).
        let descriptor = unsafe { Self::read_descriptor(vtable, handle)? };
        let capabilities = unsafe { Self::read_capabilities(vtable, handle)? };

        Ok(Self {
            vtable,
            handle,
            descriptor,
            capabilities,
            active_sink: None,
        })
    }

    /// Reads + owns the descriptor mirror. See [`marshal::descriptor_to_core`].
    ///
    /// # Safety
    /// `handle` must be a live handle from this `vtable`.
    unsafe fn read_descriptor(
        vtable: &NsiDriverVTable,
        handle: NsiDeviceHandle,
    ) -> Result<DeviceDescriptor> {
        let mut raw = core::mem::MaybeUninit::<NsiDeviceDescriptor>::uninit();
        // SAFETY: out pointer is valid + writable.
        let st = unsafe { (vtable.descriptor)(handle, raw.as_mut_ptr()) };
        status_to_result(status_from_raw(st))?;
        // SAFETY: a successful status means the driver initialised `raw`.
        let raw = unsafe { raw.assume_init() };
        // SAFETY: inner pointers valid for the duration of this copy.
        Ok(unsafe { marshal::descriptor_to_core(&raw) })
    }

    /// Reads + owns the capabilities mirror. See [`marshal::capabilities_to_core`].
    ///
    /// # Safety
    /// `handle` must be a live handle from this `vtable`.
    unsafe fn read_capabilities(
        vtable: &NsiDriverVTable,
        handle: NsiDeviceHandle,
    ) -> Result<Capabilities> {
        let mut raw = core::mem::MaybeUninit::<crate::mirror::NsiCapabilities>::uninit();
        // SAFETY: out pointer is valid + writable.
        let st = unsafe { (vtable.capabilities)(handle, raw.as_mut_ptr()) };
        status_to_result(status_from_raw(st))?;
        // SAFETY: success implies `raw` is initialised.
        let raw = unsafe { raw.assume_init() };
        // SAFETY: inner pointers valid for the duration of this copy.
        Ok(unsafe { marshal::capabilities_to_core(&raw) })
    }
}

impl Drop for VTableDevice {
    fn drop(&mut self) {
        // Best-effort stop, then destroy. Errors on teardown are not actionable.
        if self.active_sink.is_some() {
            // SAFETY: handle is still live here.
            let _ = unsafe { (self.vtable.stop)(self.handle) };
            self.active_sink = None;
        }
        // SAFETY: handle came from this vtable's `create` and is destroyed once.
        unsafe { (self.vtable.destroy)(self.handle) };
    }
}

impl NeuralDevice for VTableDevice {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn open(&mut self, cfg: &StreamConfig) -> Result<()> {
        let raw = marshal::stream_config_to_mirror(cfg);
        // SAFETY: handle live; `&raw` is a valid config pointer for the call.
        let st = unsafe { (self.vtable.open)(self.handle, &raw) };
        status_to_result(status_from_raw(st))
    }

    fn start(&mut self, sink: &dyn FrameSink) -> Result<()> {
        // The driver invokes our C trampolines from its RT thread; the bridge
        // must outlive the call and survive until `stop`. We install it now.
        //
        // The `FrameSink` is borrowed for the lifetime of `start`/`stop`, but
        // the trampoline needs a thin, `'static`-shaped pointer. We erase the
        // lifetime behind a raw pointer carried in the `SinkBridge`; the
        // `stop`/`Drop` contract guarantees the driver stops calling before the
        // borrow ends.
        let bridge = Arc::new(SinkBridge::new(sink));
        let callbacks = bridge.callbacks();

        // SAFETY: handle live; `&callbacks` valid for the call; `bridge` is kept
        // alive in `self.active_sink` until `stop`, so the `sink` pointer the
        // trampolines dereference stays valid.
        let st = unsafe { (self.vtable.start)(self.handle, &callbacks) };
        let res = status_to_result(status_from_raw(st));
        if res.is_ok() {
            self.active_sink = Some(bridge);
        }
        res
    }

    fn stop(&mut self) -> Result<()> {
        // SAFETY: handle live.
        let st = unsafe { (self.vtable.stop)(self.handle) };
        let res = status_to_result(status_from_raw(st));
        // Drop the bridge only after the driver has quiesced.
        self.active_sink = None;
        res
    }

    fn stimulate(&mut self, cmd: &StimulationCommand<'_>) -> Result<StimAck> {
        let header = cmd.header() as *const _;
        let trailer = cmd.trailer();
        let mut ack = core::mem::MaybeUninit::<NsiStimAck>::uninit();
        // SAFETY: handle live; header/trailer borrowed for the call; out_ack writable.
        let st = unsafe {
            (self.vtable.stimulate)(
                self.handle,
                header,
                trailer.as_ptr(),
                trailer.len(),
                ack.as_mut_ptr(),
            )
        };
        status_to_result(status_from_raw(st))?;
        // SAFETY: success implies the driver initialised `ack`.
        Ok(unsafe { ack.assume_init() }.into())
    }

    fn clock(&self) -> ClockInfo {
        let mut raw = core::mem::MaybeUninit::<NsiClockInfo>::uninit();
        // SAFETY: handle live; out pointer valid + writable.
        let st = unsafe { (self.vtable.clock)(self.handle, raw.as_mut_ptr()) };
        if !status_from_raw(st).is_ok() {
            // The trait signature is infallible; surface a degraded free-running
            // model rather than panic on a misbehaving driver.
            return ClockInfo {
                domain_id: self.descriptor.device_id as u16,
                source: nsi_core::clock::ClockSource::DeviceFree,
                nominal_rate_milli_hz: 0,
                est_offset_ns: 0,
                est_drift_ppb: 0,
                uncertainty_ns: nsi_core::frame::SYNC_UNCERTAINTY_UNKNOWN,
            };
        }
        // SAFETY: success implies `raw` is initialised.
        unsafe { raw.assume_init() }.to_core()
    }
}

// ---------------------------------------------------------------------------
// SinkBridge — adapts the host `&dyn FrameSink` to the C callback table.
// ---------------------------------------------------------------------------

/// Holds the type-erased host sink and the `extern "C"` trampolines the driver
/// calls. Boxed and kept alive by [`VTableDevice`] for the duration of a stream.
///
/// The trampolines reconstruct a borrowed [`AcquisitionFrame`] / [`DeviceEvent`]
/// from the raw pointers and forward to the host [`FrameSink`]. No allocation on
/// `on_frame`.
struct SinkBridge {
    /// Type-erased pointer to the host `&dyn FrameSink`. Valid until `stop`.
    sink: *const dyn FrameSink,
}

// SAFETY: the bridge only reads through `sink` on the driver's RT thread; the
// `FrameSink` trait requires `Sync`, and the lifetime is held by `start`/`stop`.
unsafe impl Send for SinkBridge {}
unsafe impl Sync for SinkBridge {}

impl SinkBridge {
    fn new(sink: &dyn FrameSink) -> Self {
        // Erase the borrow's lifetime to a raw pointer; validity is enforced by
        // the start/stop/Drop ordering in `VTableDevice` (the driver is
        // guaranteed to stop calling the trampolines before the `sink` borrow
        // ends). A plain `as` cast cannot drop the lifetime (the field type is
        // `+ 'static`), so we transmute the lifetime away explicitly.
        //
        // SAFETY: this only erases the lifetime of an already-valid `&dyn
        // FrameSink`; no provenance or type change. The erased pointer is never
        // dereferenced after the original borrow ends, per the `start`/`stop`/
        // `Drop` contract documented on `VTableDevice` and `SinkBridge`.
        let sink: *const dyn FrameSink =
            unsafe { core::mem::transmute::<*const dyn FrameSink, *const dyn FrameSink>(sink) };
        Self { sink }
    }

    /// Builds the C callback table referring back to this bridge.
    fn callbacks(self: &Arc<Self>) -> NsiFrameCallbacks {
        NsiFrameCallbacks {
            sink: Arc::as_ptr(self) as *mut core::ffi::c_void,
            on_frame: trampoline_on_frame,
            on_event: trampoline_on_event,
        }
    }
}

/// `extern "C"` trampoline: rebuilds a borrowed frame and forwards it.
///
/// # Safety
/// `sink` must be an `Arc<SinkBridge>` pointer from [`SinkBridge::callbacks`];
/// `header` valid; `payload` valid for `payload_len`.
unsafe extern "C" fn trampoline_on_frame(
    sink: crate::mirror::NsiSinkHandle,
    header: *const nsi_core::frame::AcquisitionFrameHeader,
    payload: *const u8,
    payload_len: usize,
) {
    // SAFETY: `sink` is the `Arc<SinkBridge>` raw pointer we installed.
    let bridge = unsafe { &*(sink as *const SinkBridge) };
    // SAFETY: caller guarantees header/payload validity for the call.
    let header = unsafe { &*header };
    let payload = if payload_len == 0 {
        &[][..]
    } else {
        // SAFETY: valid for `payload_len` bytes per the callback contract.
        unsafe { core::slice::from_raw_parts(payload, payload_len) }
    };
    let frame = AcquisitionFrame::new_unchecked(header, payload);
    // SAFETY: bridge.sink valid until `stop`; FrameSink is `Sync`.
    let host = unsafe { &*bridge.sink };
    host.on_frame(&frame);
}

/// `extern "C"` trampoline: decodes a raw event and forwards it.
///
/// # Safety
/// `sink` as above; `event` a valid [`crate::vtable::NsiDeviceEvent`] pointer.
unsafe extern "C" fn trampoline_on_event(
    sink: crate::mirror::NsiSinkHandle,
    event: *const crate::vtable::NsiDeviceEvent,
) {
    // SAFETY: installed bridge pointer.
    let bridge = unsafe { &*(sink as *const SinkBridge) };
    // SAFETY: caller guarantees a valid event pointer.
    let raw = unsafe { &*event };
    let decoded = marshal::event_to_core(raw);
    if let Some(ev) = decoded {
        // SAFETY: bridge.sink valid for the call.
        let host = unsafe { &*bridge.sink };
        host.on_event(&ev);
    }
}

// Silence the unused-import lint for `DeviceEvent` when only referenced in docs
// of the trampoline; it is used via `marshal::event_to_core`'s return type.
const _: fn(&DeviceEvent) = |_| {};
