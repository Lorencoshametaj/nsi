//! Capability-honesty checks.
//!
//! A device's [`nsi_core::Capabilities`] are a *promise*. The stream it actually
//! produces MUST stay within that promise:
//!
//! - every emitted `dtype` was advertised in [`Capabilities::dtypes`];
//! - `n_channels` never exceeds [`Capabilities::max_channels`];
//! - the planar layout flag is only ever set if [`nsi_core::Features::PLANAR_LAYOUT`]
//!   was advertised;
//! - every frame carries a known [`nsi_core::FrameKind`] and a payload length
//!   consistent with its `dtype`/`n_channels`/`n_samples`.
//!
//! The "query before use" doctrine of the core means a silent
//! lowest-common-denominator is itself a failure: a device must not emit
//! something it never claimed.
//!
//! [`Capabilities::dtypes`]: nsi_core::Capabilities::dtypes
//! [`Capabilities::max_channels`]: nsi_core::Capabilities::max_channels

use crate::harness::FrameRecord;
use crate::report::{CheckOutcome, Violation};
use nsi_core::{Capabilities, Dtype, Features, FrameFlags, FrameKind};

/// Validates that every recorded frame stays within the advertised caps.
#[must_use]
pub fn check(frames: &[FrameRecord], caps: &Capabilities) -> CheckOutcome {
    let mut outcome = CheckOutcome::pass();
    let planar_ok = caps.features.contains(Features::PLANAR_LAYOUT);

    for f in frames {
        // Known frame kind.
        if FrameKind::from_u8(f.frame_kind).is_none() {
            outcome.push(Violation::new(
                "capability.frame_kind",
                format!("unknown frame_kind=0x{:02x} (seq={})", f.frame_kind, f.seq),
            ));
        }

        // dtype advertised?
        match Dtype::from_u8(f.dtype) {
            None => outcome.push(Violation::new(
                "capability.dtype_unknown",
                format!("unknown dtype byte {} (seq={})", f.dtype, f.seq),
            )),
            Some(dt) => {
                if !caps.dtypes.contains(&dt) {
                    outcome.push(Violation::new(
                        "capability.dtype",
                        format!("emitted undeclared dtype {dt:?} (seq={})", f.seq),
                    ));
                }
                // Payload length must equal n_channels * n_samples * sizeof(dtype).
                let expected = (f.n_channels as usize)
                    .checked_mul(f.n_samples as usize)
                    .and_then(|p| p.checked_mul(dt.size()));
                match expected {
                    Some(exp) if exp == f.payload_len => {}
                    Some(exp) => outcome.push(Violation::new(
                        "capability.payload_len",
                        format!(
                            "payload {} bytes != expected {exp} (seq={})",
                            f.payload_len, f.seq
                        ),
                    )),
                    None => outcome.push(Violation::new(
                        "capability.payload_overflow",
                        format!("payload size product overflowed (seq={})", f.seq),
                    )),
                }
            }
        }

        // Channel-count honesty.
        if f.n_channels as u32 > caps.max_channels {
            outcome.push(Violation::new(
                "capability.max_channels",
                format!(
                    "n_channels {} exceeds advertised max {} (seq={})",
                    f.n_channels, caps.max_channels, f.seq
                ),
            ));
        }

        // Planar layout honesty.
        if FrameFlags::from_bits(f.flags).is_planar() && !planar_ok {
            outcome.push(Violation::new(
                "capability.planar",
                format!(
                    "PLANAR flag set but PLANAR_LAYOUT feature not advertised (seq={})",
                    f.seq
                ),
            ));
        }
    }

    outcome
}
