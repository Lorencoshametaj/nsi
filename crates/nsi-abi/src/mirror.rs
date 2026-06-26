//! `#[repr(C)]` mirror structs for the metadata that crosses the C ABI.
//!
//! The rich in-process types in [`nsi_core::device`] and [`nsi_core::clock`]
//! use `String`, `Vec`, and `Option`, none of which have a stable C layout. The
//! ABI therefore exposes flattened, pointer-based mirrors. A driver fills these
//! out of its own storage; the host-side [`crate::wrapper`] copies them into the
//! owned core types **once**, during negotiation — never on the hot path.
//!
//! ## Ownership & lifetime convention
//!
//! All pointers in these structs are **borrows owned by the driver**. They must
//! remain valid until the corresponding object is released (e.g. for a
//! descriptor, until the device is destroyed). The host copies eagerly and does
//! not retain the pointers. Slices are `(ptr, len)` pairs; a `len == 0` slice
//! may carry a null or dangling-but-aligned `ptr`. UTF-8 strings are
//! `(ptr: *const u8, len: usize)` byte spans (not NUL-terminated).

use core::ffi::c_void;

use nsi_core::clock::{ClockInfo, ClockSource};
use nsi_core::version::Version;

/// A borrowed `(ptr, len)` byte span, used for UTF-8 strings and POD arrays
/// crossing the ABI.
///
/// The `ptr` is owned by the driver and must outlive the call that returned it
/// (see the module ownership convention). For `len == 0`, `ptr` may be null.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NsiSlice {
    /// Pointer to the first element. May be null iff `len == 0`.
    pub ptr: *const u8,
    /// Number of bytes addressed by `ptr`.
    pub len: usize,
}

impl NsiSlice {
    /// An empty slice (`ptr == null`, `len == 0`).
    pub const EMPTY: NsiSlice = NsiSlice {
        ptr: core::ptr::null(),
        len: 0,
    };

    /// Borrows a Rust byte slice as an [`NsiSlice`].
    ///
    /// The returned span borrows `bytes`; it is valid only as long as `bytes`
    /// is. Used by drivers written in Rust to publish their metadata.
    #[inline]
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            ptr: bytes.as_ptr(),
            len: bytes.len(),
        }
    }

    /// Reborrows this span as a `&[u8]` for the lifetime `'a`.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for reads of `len` bytes and properly aligned for the
    /// duration of `'a`, per the module ownership convention. For `len == 0`
    /// this returns an empty slice without dereferencing `ptr`.
    #[must_use]
    pub unsafe fn as_slice<'a>(&self) -> &'a [u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: upheld by the caller (valid, aligned, lives for `'a`).
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

/// `#[repr(C)]` mirror of [`nsi_core::version::Version`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct NsiVersion {
    /// Operator-space partition (`0` = core).
    pub domain: u16,
    /// Revision within the domain.
    pub opset: u16,
}

impl From<Version> for NsiVersion {
    #[inline]
    fn from(v: Version) -> Self {
        Self {
            domain: v.domain,
            opset: v.opset,
        }
    }
}

impl From<NsiVersion> for Version {
    #[inline]
    fn from(v: NsiVersion) -> Self {
        Version::new(v.domain, v.opset)
    }
}

/// `#[repr(C)]` mirror of [`nsi_core::device::Position3D`] (micrometres).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NsiPosition3D {
    /// X (µm).
    pub x: f32,
    /// Y (µm).
    pub y: f32,
    /// Z (µm).
    pub z: f32,
}

/// `#[repr(C)]` mirror of [`nsi_core::device::Electrode`].
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NsiElectrode {
    /// Stable contact identifier.
    pub contact_id: u32,
    /// Shank index (`0` if single-shank).
    pub shank: u16,
    /// Well index (`0` if single-well).
    pub well: u16,
    /// Physical position (µm).
    pub position: NsiPosition3D,
}

/// `#[repr(C)]` mirror of [`nsi_core::device::DeviceDescriptor`].
///
/// Strings are UTF-8 `(ptr, len)` byte spans; geometry is exposed as raw arrays
/// of [`NsiElectrode`] and `u32` channel-map entries.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NsiDeviceDescriptor {
    /// Stable device identifier.
    pub device_id: u32,
    /// Descriptor schema version `(domain, opset)`.
    pub version: NsiVersion,
    /// Vendor name (UTF-8 bytes).
    pub vendor: NsiSlice,
    /// Model name (UTF-8 bytes).
    pub model: NsiSlice,
    /// Serial / hardware revision (UTF-8 bytes).
    pub serial: NsiSlice,
    /// Pointer to the first [`NsiElectrode`]; valid for `n_electrodes`.
    pub electrodes: *const NsiElectrode,
    /// Number of electrodes addressed by `electrodes`.
    pub n_electrodes: usize,
    /// Pointer to the channel→`contact_id` map (`u32`); valid for `n_channel_map`.
    pub channel_map: *const u32,
    /// Number of channel-map entries.
    pub n_channel_map: usize,
}

/// `#[repr(C)]` mirror of [`nsi_core::device::StimCaps`].
#[derive(Debug, Clone, Copy)]
#[repr(C)]
#[allow(non_snake_case)] // mirrors the wire-spec units (microamps).
pub struct NsiStimCaps {
    /// Max simultaneously addressable stim targets.
    pub max_targets: u32,
    /// Max per-phase amplitude, microamps.
    pub max_amplitude_uA: i32,
    /// `1` if arbitrary-sample waveforms are supported, else `0`.
    pub arbitrary: u8,
    /// Declared worst-case command→execution latency bound (ns).
    pub latency_bound_ns: u64,
}

/// `#[repr(C)]` mirror of [`nsi_core::device::Capabilities`].
///
/// `stim` is carried as a `(has_stim, stim)` pair because `Option` is not
/// FFI-safe. The `dtypes` and `clock_sources` arrays are raw `u8` discriminants
/// (decode via [`nsi_core::frame::Dtype::from_u8`] /
/// [`nsi_core::clock::ClockSource::from_u8`]). `extensions` are deliberately
/// **not** mirrored in v0: vendor extension discovery rides a separate,
/// out-of-band channel.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NsiCapabilities {
    /// Core waist version implemented.
    pub core_version: NsiVersion,
    /// Maximum acquisition channels.
    pub max_channels: u32,
    /// `1` if `stim` is present, else `0`.
    pub has_stim: u8,
    /// Stim capabilities; meaningful only when `has_stim == 1`.
    pub stim: NsiStimCaps,
    /// Optional negotiable feature bits (see [`nsi_core::device::Features`]).
    pub features: u64,
    /// Pointer to supported sample rates (`u64`, milli-hertz).
    pub sample_rates_milli_hz: *const u64,
    /// Number of sample-rate entries.
    pub n_sample_rates: usize,
    /// Pointer to supported dtype discriminants (`u8`).
    pub dtypes: *const u8,
    /// Number of dtype entries.
    pub n_dtypes: usize,
    /// Pointer to supported clock-source discriminants (`u8`), best→worst.
    pub clock_sources: *const u8,
    /// Number of clock-source entries.
    pub n_clock_sources: usize,
}

/// `#[repr(C)]` mirror of [`nsi_core::clock::ClockInfo`].
///
/// `source` is the raw [`ClockSource`] discriminant; decode with
/// [`ClockSource::from_u8`].
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NsiClockInfo {
    /// Clock domain this model describes.
    pub domain_id: u16,
    /// Discipline discriminant (see [`ClockSource`]).
    pub source: u8,
    /// Nominal sample/tick rate, milli-hertz.
    pub nominal_rate_milli_hz: u64,
    /// Estimated offset (ns), device clock → common base.
    pub est_offset_ns: i64,
    /// Estimated drift, parts per billion.
    pub est_drift_ppb: i64,
    /// ± uncertainty bound (ns).
    pub uncertainty_ns: u32,
}

impl From<ClockInfo> for NsiClockInfo {
    #[inline]
    fn from(c: ClockInfo) -> Self {
        Self {
            domain_id: c.domain_id,
            source: c.source as u8,
            nominal_rate_milli_hz: c.nominal_rate_milli_hz,
            est_offset_ns: c.est_offset_ns,
            est_drift_ppb: c.est_drift_ppb,
            uncertainty_ns: c.uncertainty_ns,
        }
    }
}

impl NsiClockInfo {
    /// Decodes this mirror into a core [`ClockInfo`], falling back to
    /// [`ClockSource::DeviceFree`] if `source` is an unknown discriminant.
    #[must_use]
    pub fn to_core(self) -> ClockInfo {
        ClockInfo {
            domain_id: self.domain_id,
            source: ClockSource::from_u8(self.source).unwrap_or(ClockSource::DeviceFree),
            nominal_rate_milli_hz: self.nominal_rate_milli_hz,
            est_offset_ns: self.est_offset_ns,
            est_drift_ppb: self.est_drift_ppb,
            uncertainty_ns: self.uncertainty_ns,
        }
    }
}

/// `#[repr(C)]` mirror of [`nsi_core::stim::StimAck`].
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NsiStimAck {
    /// `1` if the command was accepted and scheduled, else `0`.
    pub accepted: u8,
    /// Clock domain of `scheduled_ts`.
    pub domain_id: u16,
    /// Actual scheduled execution time; `0` if immediate / N/A.
    pub scheduled_ts: u64,
    /// ± uncertainty (ns) on `scheduled_ts`.
    pub uncertainty_ns: u32,
}

impl From<nsi_core::stim::StimAck> for NsiStimAck {
    #[inline]
    fn from(a: nsi_core::stim::StimAck) -> Self {
        Self {
            accepted: u8::from(a.accepted),
            domain_id: a.domain_id,
            scheduled_ts: a.scheduled_ts,
            uncertainty_ns: a.uncertainty_ns,
        }
    }
}

impl From<NsiStimAck> for nsi_core::stim::StimAck {
    #[inline]
    fn from(a: NsiStimAck) -> Self {
        nsi_core::stim::StimAck {
            accepted: a.accepted != 0,
            domain_id: a.domain_id,
            scheduled_ts: a.scheduled_ts,
            uncertainty_ns: a.uncertainty_ns,
        }
    }
}

/// `#[repr(C)]` mirror of [`nsi_core::device::StreamConfig`] passed to `open`.
///
/// `dtype` is the raw discriminant; `clock_source` is a `(has, value)` pair
/// (`Option` is not FFI-safe). `overflow_policy`: `0` = `DropWithGap`,
/// `1` = `BackPressure`. Booleans are `u8` (`0`/`1`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NsiStreamConfig {
    /// Negotiated wire version.
    pub version: NsiVersion,
    /// Number of channels to stream.
    pub n_channels: u32,
    /// Requested sample rate, milli-hertz.
    pub sample_rate_milli_hz: u64,
    /// Requested dtype discriminant.
    pub dtype: u8,
    /// `1` to request planar / channel-major layout.
    pub planar: u8,
    /// `1` if `clock_source` carries a preference.
    pub has_clock_source: u8,
    /// Preferred clock-source discriminant (valid iff `has_clock_source == 1`).
    pub clock_source: u8,
    /// Overflow policy: `0` = DropWithGap, `1` = BackPressure.
    pub overflow_policy: u8,
    /// Target samples-per-channel per delivered frame.
    pub chunk_samples: u32,
}

/// Opaque handle to a driver-owned device instance.
///
/// The driver returns one of these from `create`; the host threads it back
/// through every vtable call and finally to `destroy`. Its pointee layout is
/// entirely private to the driver.
pub type NsiDeviceHandle = *mut c_void;

/// Opaque handle to a host-owned [`nsi_core::device::FrameSink`].
///
/// Passed to the driver's `start` function; the driver invokes the
/// host-provided `on_frame` / `on_event` callbacks with this as their first
/// argument. Its pointee layout is private to the host.
pub type NsiSinkHandle = *mut c_void;
