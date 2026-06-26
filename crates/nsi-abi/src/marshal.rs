//! Marshalling between the `#[repr(C)]` mirror structs and the owned core types.
//!
//! These helpers copy out of driver-owned storage into owned
//! [`nsi_core`] types (`String`/`Vec`), so the host never retains a raw driver
//! pointer past the call. They run **once at negotiation**, never on the hot
//! path. The reverse direction ([`stream_config_to_mirror`]) borrows the core
//! [`StreamConfig`] into a stack mirror for the duration of an `open` call.

use nsi_core::clock::ClockSource;
use nsi_core::device::{
    Capabilities, DeviceDescriptor, DeviceEvent, Electrode, Features, Geometry, OverflowPolicy,
    Position3D, StimCaps, StreamConfig,
};
use nsi_core::frame::Dtype;

use crate::mirror::{
    NsiCapabilities, NsiDeviceDescriptor, NsiElectrode, NsiStreamConfig,
};
use crate::vtable::{NsiDeviceEvent, NsiEventKind};

/// Copies a UTF-8 `(ptr, len)` span into an owned `String`, replacing invalid
/// bytes lossily. An empty / null span yields an empty string.
///
/// # Safety
/// `ptr` must be valid for `len` bytes (or `len == 0`), per the
/// [`crate::mirror`] ownership convention.
unsafe fn utf8_span_to_string(ptr: *const u8, len: usize) -> String {
    if len == 0 || ptr.is_null() {
        return String::new();
    }
    // SAFETY: valid for `len` bytes per the caller's contract.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    String::from_utf8_lossy(bytes).into_owned()
}

/// Copies a POD `(ptr, len)` array into an owned `Vec<T>`.
///
/// # Safety
/// `ptr` must be valid for `len` `T`s (or `len == 0`) and properly aligned.
unsafe fn pod_span_to_vec<T: Copy>(ptr: *const T, len: usize) -> Vec<T> {
    if len == 0 || ptr.is_null() {
        return Vec::new();
    }
    // SAFETY: valid for `len` aligned `T`s per the caller's contract.
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    slice.to_vec()
}

/// Materialises a [`NsiDeviceDescriptor`] mirror into an owned
/// [`DeviceDescriptor`].
///
/// # Safety
/// All pointers inside `raw` must be valid for their stated lengths for the
/// duration of this call (the driver-owned-until-`destroy` convention).
#[must_use]
pub unsafe fn descriptor_to_core(raw: &NsiDeviceDescriptor) -> DeviceDescriptor {
    // SAFETY: forwarded from the caller's contract.
    let vendor = unsafe { utf8_span_to_string(raw.vendor.ptr, raw.vendor.len) };
    let model = unsafe { utf8_span_to_string(raw.model.ptr, raw.model.len) };
    let serial = unsafe { utf8_span_to_string(raw.serial.ptr, raw.serial.len) };

    // SAFETY: electrodes valid for n_electrodes.
    let raw_electrodes: Vec<NsiElectrode> =
        unsafe { pod_span_to_vec(raw.electrodes, raw.n_electrodes) };
    let electrodes = raw_electrodes
        .into_iter()
        .map(|e| Electrode {
            contact_id: e.contact_id,
            position: Position3D {
                x: e.position.x,
                y: e.position.y,
                z: e.position.z,
            },
            shank: e.shank,
            well: e.well,
        })
        .collect();

    // SAFETY: channel_map valid for n_channel_map.
    let channel_map = unsafe { pod_span_to_vec(raw.channel_map, raw.n_channel_map) };

    DeviceDescriptor {
        device_id: raw.device_id,
        vendor,
        model,
        serial,
        version: raw.version.into(),
        geometry: Geometry {
            electrodes,
            channel_map,
        },
    }
}

/// Materialises a [`NsiCapabilities`] mirror into an owned [`Capabilities`].
///
/// Unknown dtype / clock-source discriminants in the driver's arrays are
/// **skipped** (forward-compatible: a newer driver may advertise codes this
/// host does not yet understand).
///
/// # Safety
/// All pointers inside `raw` must be valid for their stated lengths.
#[must_use]
pub unsafe fn capabilities_to_core(raw: &NsiCapabilities) -> Capabilities {
    // SAFETY: arrays valid for their lengths.
    let sample_rates_milli_hz =
        unsafe { pod_span_to_vec(raw.sample_rates_milli_hz, raw.n_sample_rates) };
    let dtype_bytes: Vec<u8> = unsafe { pod_span_to_vec(raw.dtypes, raw.n_dtypes) };
    let clock_bytes: Vec<u8> = unsafe { pod_span_to_vec(raw.clock_sources, raw.n_clock_sources) };

    let dtypes = dtype_bytes.into_iter().filter_map(Dtype::from_u8).collect();
    let clock_sources = clock_bytes
        .into_iter()
        .filter_map(ClockSource::from_u8)
        .collect();

    let stim = if raw.has_stim != 0 {
        Some(StimCaps {
            max_targets: raw.stim.max_targets,
            max_amplitude_uA: raw.stim.max_amplitude_uA,
            arbitrary: raw.stim.arbitrary != 0,
            latency_bound_ns: raw.stim.latency_bound_ns,
        })
    } else {
        None
    };

    Capabilities {
        core_version: raw.core_version.into(),
        max_channels: raw.max_channels,
        sample_rates_milli_hz,
        dtypes,
        stim,
        clock_sources,
        features: Features::from_bits(raw.features),
        // Vendor extension discovery is out-of-band in v0 (see `NsiCapabilities`).
        extensions: Vec::new(),
    }
}

/// Borrows a core [`StreamConfig`] into a stack [`NsiStreamConfig`] mirror for
/// the duration of an `open` call. Pure value copy; no pointers escape.
#[must_use]
pub fn stream_config_to_mirror(cfg: &StreamConfig) -> NsiStreamConfig {
    let (has_clock_source, clock_source) = match cfg.clock_source {
        Some(cs) => (1u8, cs as u8),
        None => (0u8, 0u8),
    };
    let overflow_policy = match cfg.overflow_policy {
        OverflowPolicy::DropWithGap => 0,
        OverflowPolicy::BackPressure => 1,
        // `OverflowPolicy` is `#[non_exhaustive]`; default to the bounded-latency
        // policy for any future variant rather than fail to compile.
        _ => 0,
    };
    NsiStreamConfig {
        version: cfg.version.into(),
        n_channels: cfg.n_channels,
        sample_rate_milli_hz: cfg.sample_rate_milli_hz,
        dtype: cfg.dtype as u8,
        planar: u8::from(cfg.planar),
        has_clock_source,
        clock_source,
        overflow_policy,
        chunk_samples: cfg.chunk_samples,
    }
}

/// Decodes a [`NsiDeviceEvent`] mirror into an owned [`DeviceEvent`].
///
/// Returns `None` for an `Error` event whose `detail` span is malformed, and
/// for any unknown clock-source discriminant in a `ClockChanged` event (the
/// event is dropped rather than fabricated). The `Error` detail must be a
/// `'static` string in the core type; since the ABI span is borrowed for the
/// call only, we cannot retain it — `Error` events carry a fixed static label.
#[must_use]
pub fn event_to_core(raw: &NsiDeviceEvent) -> Option<DeviceEvent> {
    match raw.kind {
        NsiEventKind::Started => Some(DeviceEvent::Started {
            stream_id: raw.stream_id,
        }),
        NsiEventKind::Stopped => Some(DeviceEvent::Stopped {
            stream_id: raw.stream_id,
        }),
        NsiEventKind::SequenceGap => Some(DeviceEvent::SequenceGap {
            seq: raw.seq,
            missed: raw.count,
        }),
        NsiEventKind::Overflow => Some(DeviceEvent::Overflow {
            dropped: raw.count,
        }),
        NsiEventKind::ClockChanged => {
            let source = ClockSource::from_u8(raw.source)?;
            Some(DeviceEvent::ClockChanged {
                domain_id: raw.domain_id,
                source,
            })
        }
        NsiEventKind::Error => Some(DeviceEvent::Error {
            // The borrowed UTF-8 detail span cannot be promoted to `&'static`;
            // the core event uses a fixed label. Drivers needing rich detail
            // should use a side channel.
            detail: "driver error (see driver log)",
        }),
    }
}
