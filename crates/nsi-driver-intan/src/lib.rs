//! # nsi-driver-intan — a real-hardware NSI device for Intan RHX over TCP
//!
//! [`IntanRhxDevice`] is a [`NeuralDevice`](nsi_core::device::NeuralDevice) that
//! talks to **Intan RHX** — Intan Technologies' free data-acquisition software,
//! which drives the physical RHD/RHS boards — over its documented TCP interface.
//! RHX exposes a **text command** port (default 5000) and a **binary
//! waveform-data** port (default 5001). This driver is a pure-`std` TCP client
//! ([`std::net::TcpStream`] + [`std::thread`]): **no Opal-Kelly / FPGA SDK, no C,
//! no external cargo crates**, and it builds offline.
//!
//! ## How it works
//!
//! - [`open`](nsi_core::device::NeuralDevice::open) connects to the command port,
//!   confirms the sample rate, clears prior outputs, enables wideband TCP output
//!   on the configured amplifier channels, and arms the waveform-data socket.
//! - [`start`](nsi_core::device::NeuralDevice::start) connects to the data port,
//!   sends `set runmode run`, and spawns a reader thread that pulls byte-exact
//!   **waveform data blocks** (magic `0x2ef07a08`, 128 frames/block, `uint32`
//!   timestamp + `uint16`-per-channel samples, little-endian), decodes them with
//!   [`protocol::decode_block`], and delivers borrowed
//!   [`AcquisitionFrame`](nsi_core::frame::AcquisitionFrame)s (one per block,
//!   interleaved `i16` payload) to the [`FrameSink`](nsi_core::device::FrameSink).
//! - [`stop`](nsi_core::device::NeuralDevice::stop) halts the reader and sends
//!   `set runmode stop`.
//!
//! Amplifier samples convert to microvolts via
//! [`protocol::sample_to_microvolts`] (`0.195 * (sample - 32768)`).
//!
//! ## Testing without hardware
//!
//! The [`mock`] module is a byte-exact mock RHX server: a [`std::net::TcpListener`]
//! pair (command + data) that answers the handshake and streams synthetic blocks
//! in the **exact** documented format. Pointing [`IntanRhxDevice`] at it lets the
//! whole driver be exercised with zero hardware; the only thing left for the real
//! board is a short live smoke test. See [`protocol`] for the cited byte spec.
//!
//! ## Safety note
//!
//! The crate is `#![deny(unsafe_code)]`. The reader thread shares the borrowed
//! `&dyn FrameSink` across a thread boundary; this is sound only because the
//! device joins that thread in `stop`/`Drop` **before** the borrow can end, and
//! `FrameSink: Sync`. That single bridge is the one localized `unsafe` block in
//! the crate, fully documented at its definition in [`device`].

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![deny(unsafe_code)]

pub mod device;
pub mod mock;
pub mod protocol;

pub use device::{IntanRhxConfig, IntanRhxDevice};
pub use mock::{MockConfig, MockRhxServer};
pub use protocol::{sample_to_microvolts, DecodedBlock};
