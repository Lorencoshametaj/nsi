# Neural Substrate Interface (NSI) — Specification v0

> **Status:** DRAFT / pre-implementation. This is *commit #1* — the least reversible decision in the project. Sections marked **⚠ LOCK** define the wire/ABI contract and must be frozen before drivers are written; sections marked **🔧 OPEN** are deliberately deferred.
>
> **Working name:** NSI (the spec) / `nsid` (the reference runtime). Rename freely.
>
> **What this is:** the *narrow waist* for real-time, vendor-agnostic wet-electrophysiology I/O. One typed, time-synchronized stream + symmetric stimulation envelope that any neural rig (MaxWell, Intan, Neuropixels/Open Ephys, Cortical Labs CL1, FinalSpark) can lower *into* and any tool can read *from*. Producers and consumers integrate as `m + n` adapters, not `m × n`.
>
> **What this is NOT:** an analysis library, a spike sorter, a simulator, a storage format. It interoperates with NWB/SpikeInterface/LSL/Open Ephys — it does not replace them.

---

## 0. Design principles (non-negotiable)

1. **The waist is the minimal invariant every rig already needs** — timestamped, channel-indexed sample frames + electrode/well geometry + stimulation envelope + clock/sync contract. NOT the union of vendor features. (Lesson: IP promises only best-effort delivery of addressed packets.)
2. **Real-time AND bidirectional from commit #1.** Acquisition and stimulation are co-equal. A file-centric offline model (NEO's mistake) cannot express real-time stim and cannot be retrofitted with closed-loop without an ABI break.
3. **Dual data path.** A fixed-layout POD binary frame on the hard-RT hot path (zero-copy, SIMD-friendly); a rich self-describing schema (NWB-style) only for descriptors and at-rest. Never pay HDF5/parse cost per sample.
4. **Buffer-granular contract.** Drivers deliver/consume *chunks* (`process_chunk(N)`), never per-sample. The FFI/vtable hit amortizes over thousands of samples (~1.2× overhead instead of ~3.4×).
5. **Wide waist, not a god-interface.** Four small non-overlapping primitives, each independently versioned, so the waist stays evolvable and does not self-ossify.
6. **Mandatory core + negotiated capabilities** with graceful fallback (Vulkan `vkGetPhysicalDeviceFeatures2` model). Power users are never reduced to lowest-common-denominator; the core still guarantees a baseline.
7. **Honest, uncertainty-quantified time** across heterogeneous hardware. Never pretend software sync hides on-device delay — *surface* the uncertainty bound. This is the moat.
8. **The conformance suite IS the contract.** A driver is valid iff it passes the suite; we never deep-review third-party drivers.

---

## 1. The four waist primitives ⚠ LOCK

| Primitive | Direction | Carries |
|---|---|---|
| `AcquisitionStream` | device → host | timestamped, channel-indexed sample frames |
| `StimulationSink` | host → device | symmetric stimulation command envelope |
| `DeviceDescriptor` | static / negotiated | identity + electrode/well geometry + `Capabilities` |
| `ClockSync` | metadata / service | clock-domain model: offset, drift, **uncertainty bound** |

Core (mandatory for *every* device): `AcquisitionStream` + `DeviceDescriptor` + `ClockSync`. `StimulationSink` and everything else are negotiated capabilities.

---

## 2. Hot-path wire format ⚠ LOCK

### 2.1 `AcquisitionFrame` — 64-byte POD header + contiguous payload

POD, fixed size, cache-line-aligned. This is the *exact* condition for loaned-message zero-copy. No per-sample parsing.

```
offset size field                type    notes
  0     1   frame_kind           u8      0=ACQ 1=STIM_ACK 2=EVENT 3=CONTROL
  1     1   dtype                u8      0=i16 1=i32 2=f32 3=u16 4=i8  (see §2.3)
  2     1   header_version       u8      = 0 for this spec
  3     1   flags                u8      bit0 layout_planar; bit1 seq_gap_before;
                                         bit2 saturated; bit3 clock_unmapped
  4     2   domain_id            u16     clock domain this frame's ts belongs to
  6     2   n_channels           u16     channels in this frame
  8     4   device_id            u32     stable per opened device
 12     4   stream_id            u32     stable per opened stream
 16     8   seq                  u64     monotonic frame counter (gap detection)
 24     4   n_samples            u32     samples PER CHANNEL in this frame
 28     4   sync_uncertainty_ns  u32     ± bound mapping device_clock_ts→common base;
                                         0xFFFFFFFF = unknown
 32     8   device_clock_ts      u64     device clock ticks at sample 0 (raw)
 40     8   host_recv_ts_ns      u64     host CLOCK_MONOTONIC_RAW at ingest; 0=unset
 48     8   t_mono_ns            u64     estimated common-timebase ns for sample 0;
                                         0 = not mapped (consumer must use ClockSync)
 56     8   reserved             u64     must be 0
======  64 bytes total
```

Payload immediately follows the header, contiguous:
- `payload_bytes = n_channels * n_samples * sizeof(dtype)`
- **Default layout = interleaved / sample-major** (`flags.layout_planar = 0`): `[t0:ch0..chN-1][t1:ch0..chN-1]...` — matches how ADC hardware streams; zero-copy from the device.
- **Planar / channel-major** (`flags.layout_planar = 1`): `[ch0:t0..tN-1][ch1:...]...` — better for per-channel SIMD filtering. A pipeline stage may transpose; the core never forces it.

`sample_rate` is **NOT** in the frame — it lives in the negotiated `StreamConfig`/`DeviceDescriptor` (constant per stream). Keeping it out of the hot path is deliberate.

### 2.2 `StimulationCommand` — symmetric envelope ⚠ LOCK (parametric) / 🔧 OPEN (arbitrary)

```
offset size field            type   notes
  0     1   cmd_kind         u8     0=parametric_biphasic 1=arbitrary_samples
  1     1   target_mode      u8     0=channel_bitmap 1=channel_list 2=all
  2     1   timing_mode      u8     0=immediate 1=at_device_ts 2=at_t_mono_ns
  3     1   flags            u8
  4     2   domain_id        u16    timebase for schedule_ts
  6     2   n_targets        u16
  8     8   schedule_ts      u64    device_clock_ts or t_mono_ns per timing_mode
 16     4   amplitude_uA     i32    parametric: per-phase current (µA)
 20     4   phase_us         u32    parametric: phase width
 24     4   interphase_us    u32    parametric: inter-phase gap
 28     4   period_us        u32    parametric: inter-pulse period
 32     4   n_pulses         u32    parametric: pulse count (0 = continuous until stop)
 36     4   reserved         u32
======  40-byte header, then:
  target list/bitmap, then (cmd_kind=1) arbitrary waveform payload (dtype-typed)
```

Parametric biphasic is the **core** stim contract. Arbitrary-sample waveforms are a negotiated capability (`cap.stim_arbitrary`). Stim expressiveness beyond biphasic is **🔧 OPEN** (see §9).

### 2.3 `dtype` registry ⚠ LOCK
`0=i16, 1=i32, 2=f32, 3=u16, 4=i8`. New dtypes are append-only. `i16` is the default and the conformance baseline.

---

## 3. Capability model & negotiation ⚠ LOCK

```rust
pub struct Capabilities {
    pub core_version: (u16, u16),        // (domain, opset) — see §6
    pub max_channels: u32,
    pub sample_rates_milli_hz: Vec<u64>, // discrete supported rates
    pub dtypes: Vec<u8>,
    pub stim: Option<StimCaps>,          // None = acquisition-only device
    pub clock_sources: Vec<ClockSource>, // best→worst available
    pub features: u64,                   // bitset of optional features
    pub extensions: Vec<ExtId>,          // namespaced vendor extensions
}
```

- **Query before use.** The host calls `capabilities()`, picks a fast path if a feature is present, a documented fallback if not. No silent lowest-common-denominator.
- **Extensions** live in vendor namespaces (`maxwell.axon_tracking`) and are written in the *same* schema language (NWB NDX model). Promotion to core only when **≥2 independent vendors** implement a feature (OpenGL `ext → EXT → ARB → core` ladder).

---

## 4. Driver contract ⚠ LOCK

### 4.1 Rust trait (in-process / reference drivers)

```rust
pub trait NeuralDevice: Send {
    fn descriptor(&self) -> &DeviceDescriptor;
    fn capabilities(&self) -> &Capabilities;

    /// Negotiate; validates StreamConfig against capabilities.
    fn open(&mut self, cfg: &StreamConfig) -> Result<()>;

    /// Begin streaming. `sink` is called with BORROWED chunks on the RT thread.
    /// The driver MUST NOT allocate on this path after start().
    fn start(&mut self, sink: &dyn FrameSink) -> Result<()>;
    fn stop(&mut self) -> Result<()>;

    /// Only present if capabilities().stim.is_some().
    fn stimulate(&mut self, cmd: &StimulationCommand) -> Result<StimAck>;

    fn clock(&self) -> ClockInfo;
}

/// Buffer-granular. Called with a whole frame, never per-sample.
pub trait FrameSink: Sync {
    fn on_frame(&self, frame: &AcquisitionFrame<'_>);
    fn on_event(&self, ev: &DeviceEvent);
}
```

- **`open`/`stop` on a control thread; `start` streams on an isolated RT thread.** Probe/bind never on the hot path.
- **No allocation, no locks, no syscalls on the `on_frame` path.** Verified by the conformance suite against the emulator driver.

### 4.2 Stable C ABI (out-of-process / vendor `.so`/`.dll`) ⚠ LOCK

Vendors ship a dynamic library in any language; the core `dlopen`s it. The plugin exports one entry point returning a versioned vtable (Vulkan ICD model):

```c
typedef struct {
    uint32_t abi_version;            /* = NSI_ABI_V0 */
    NsiStatus (*descriptor)(void* dev, NsiDeviceDescriptor* out);
    NsiStatus (*capabilities)(void* dev, NsiCapabilities* out);
    NsiStatus (*open)(void* dev, const NsiStreamConfig* cfg);
    /* sink: callback + opaque ctx; frame ptr is borrowed, valid only during call */
    NsiStatus (*start)(void* dev, NsiFrameCb sink, void* ctx);
    NsiStatus (*stop)(void* dev);
    NsiStatus (*stimulate)(void* dev, const NsiStimCommand* cmd, NsiStimAck* ack);
    NsiStatus (*clock)(void* dev, NsiClockInfo* out);
    void      (*destroy)(void* dev);
} NsiDriverVTable;

const NsiDriverVTable* nsi_driver_entry_v0(void);
```

- **Never redistribute vendor binaries.** The driver `dlopen`s the *user-installed* vendor SDK (SpikeGLX/Open Ephys posture — legally safe). Pin the SDK version; gate it in CI. Wall off any reverse-engineering from the open driver tree (EULA/NDA is contract law; consult a lawyer before sniffing protocols).
- For closed hardware (MaxWell, IMEC, CL1) the driver degrades to a **shim that translates the vendor SDK into NSI frames**, inheriting that SDK's latency/throughput ceiling (§9, open question).

---

## 5. Clock & synchronization model ⚠ LOCK (the crown jewel)

Every source lands on a common timebase *with a quantified uncertainty bound*. Three-tier hierarchy, best→worst:

```rust
pub enum ClockSource {
    HardwareBarcode,  // shared TTL sync/barcode line (Open Ephys-style, <0.1ms/3d)
    Ptp,              // IEEE-1588, HW MAC/PHY timestamping (sub-µs)
    HostNtp,          // LSL-style 4-timestamp exchange (~150µs jitter)
    DeviceFree,       // free-running device clock, no discipline
}

pub struct ClockInfo {
    pub domain_id: u16,
    pub source: ClockSource,
    pub nominal_rate_milli_hz: u64,
    pub est_offset_ns: i64,        // device_clock → common base
    pub est_drift_ppb: i64,        // parts per billion
    pub uncertainty_ns: u32,       // ± bound; surfaced, never hidden
}
```

- Each frame is tagged `(device_clock_ts, domain_id)`. The `ClockSync` service fits a per-domain `offset + drift` model against the best available reference and publishes `ClockInfo`.
- The runtime fills `t_mono_ns` + `sync_uncertainty_ns` per frame when a mapping exists; otherwise sets `flags.clock_unmapped` and the consumer uses `ClockInfo`.
- **Software sync cannot see on-device delay (ADC/USB/driver pipeline)** — only a hardware event line fixes that residual. Do NOT pretend otherwise: report `uncertainty_ns` honestly. Jitter correction (RLS) must be **disable-able per stream** (it worsens alignment for irregular-rate sources).

---

## 6. At-rest / metadata model & versioning

- **Descriptor schema** (self-describing, one formal schema language, NWB-style core neurodata types): device identity, electrode/well **geometry** (ProbeInterface-style: `x,y,z`, shank, well, contact id), channel→electrode map, gains/units, stim capabilities, clock metadata. Vendor extensions written in the same language, namespaced.
- **Version tag `(domain: u16, opset: u16)`** on every stream and descriptor (ONNX opset model). Producer (e.g. a CL1) and consumer negotiate the minimum compatible `(domain, opset)` at `open()`; **mismatch is a hard, explicit error** — producer/consumer version skew is the #1 deployment failure, so negotiate from day 1.
- **Interop mapping (downstream, not core):** `AcquisitionStream` → NWB `ElectricalSeries`; geometry → NWB electrodes table; stim → events; dump Zarr/binary + probe geometry readable by **SpikeInterface** (inherit 9+ sorters free); LSL inlet/outlet bridge for the long tail of 150+ slow devices.

---

## 7. Conformance — the suite IS the contract ⚠ LOCK

A driver is NSI-v0 conformant iff, run against the harness, it:
1. emits monotonic `seq`; reports every gap via `flags.seq_gap_before` (no silent loss);
2. emits non-decreasing `device_clock_ts` within a domain;
3. reports `Capabilities` that match observed behavior (capability honesty test);
4. on the `on_frame` path: zero heap allocation, zero locks (verified via the emulator harness);
5. (stim devices) completes a stim round-trip within its declared latency bound;
6. survives the overflow test with the declared policy (drop-with-gap vs back-pressure);
7. passes the **reference closed-loop equivalence test**: an identical closed-loop workflow produces equivalent behavior across the emulator and the real driver.

Portability is sold on *verified equivalence of a reference closed-loop protocol*, not on API surface.

---

## 8. v0 implementation scope (the kernel slice you build first)

**In scope for v0 — build kernel-out:**
1. **Transport + clock kernel (Rust):** device table, transport-translation ABI (extend ONI/`liboni` below — do NOT reinvent GB/s transport), lock-free **SPSC** lane per device with per-edge overflow policy, **loaned-message** on a pre-allocated SHM pool (iceoryx-style: borrow → write-in-place → publish → take → release). Clock-domain abstraction with uncertainty.
2. **Emulator + replay driver FIRST** ⭐ — synthetic N-channel generator + DANDI dataset replay. Develop and CI-test ~90% of the OS with **zero hardware**. Highest-leverage move for a solo founder.
3. **First two real drivers:** **Open Ephys/ONIX** and **Intan** (open, cheapest entry, Rhythm/RHX forkable). Extend ONI underneath.
4. **The benchmark** (the public credibility artifact): sustain ≥1024 ch @ 20–30 kHz with **live NWB/Zarr writing at constant memory**, measured vs a Python (`pynwb`/`h5`/SpikeInterface) baseline on the *same* machine + dataset. Report: sustained throughput (→ TB/h), p99 frame jitter, allocations on hot path (target: 0), memory flat.

**Out of scope for v0:** MaxWell/3Brain/Neuropixels drivers (client-funded later), full spike sorting, the hosted control-plane, the `ProcessModel`/PyNN bridge, arbitrary-waveform stim.

**Hot-path rules (carry from blueprint):** all abstraction cost in one-time negotiation; steady state = pure pointer-passing. SPSC only on the hot path, never MPMC. CSP only for the control plane (pure-CSP on the data path forced Lava into a 10× rewrite). Make copy-fallbacks (non-POD, wrong QoS) **noisy/observable** — a silent revert-to-copy blows the latency budget without an error.

---

## 9. 🔧 OPEN — least-reversible questions to validate BEFORE freezing

1. **Waist abstraction level** (the single least-reversible choice): is `(timestamped channel frame + geometry + parametric stim + clock)` the right invariant, or too rich / too poor? Validate against 3 real device models (HD-MEA, probe, wet CL1) before lock.
2. **Default payload layout:** interleaved (hardware-native, zero-copy) vs planar (SIMD-native). Current default = interleaved. Confirm against the filtering hot path.
3. **How low does ONI go for hardware you don't co-design?** Real latency/throughput ceiling through a wrapped MaxWell/CL1 SDK — is it enough for the promised sub-ms cross-vendor closed loop, or does the shim path cap it?
4. **Live hardware sync line:** barcode/TTL ingest is usually aligned post-hoc. Can it be made live enough for real-time cross-vendor closed loop, or is that a fundamental limit?
5. **Stim expressiveness:** is parametric biphasic + arbitrary-samples enough, or do closed-loop protocols need a richer pattern language?
6. **Clock-domain granularity:** per-device, per-bus, or per-physical-clock?

---

## 10. First commits (open the editor)

```
nsi/
  nsi-core/        # frame types (§2), Capabilities (§3), traits (§4.1), errors
  nsi-abi/         # #[repr(C)] vtable + cbindgen header (§4.2)
  nsi-runtime/     # SPSC lanes, SHM loaned-message pool, clock service (§5,§8.1)
  nsi-driver-emu/  # synthetic + DANDI replay driver (§8.2)  <- FIRST
  nsi-bench/       # the public benchmark vs Python (§8.4)
  nsi-conformance/ # the suite that defines validity (§7)
  drivers/onix/    # (§8.3, after emu)
  drivers/intan/   # (§8.3, after emu)
```
Suggested first PR: `nsi-core` frame/header types + `nsi-driver-emu` generating valid `AcquisitionFrame`s + a `nsi-conformance` test asserting §7.1–7.4 against the emulator. That alone is a runnable, testable kernel with zero hardware.
