//! Closed-loop (stimulation) equivalence checks.
//!
//! The defining promise of a stim-capable NSI device is that a command issued
//! at a scheduled time is acknowledged **consistently** and its effect lands
//! **within the advertised latency bound**. A device that silently reinterprets
//! the schedule, accepts a command it cannot honour, or schedules outside its
//! own declared [`StimCaps::latency_bound_ns`] breaks the closed loop the host
//! relies on — so the suite asserts the round-trip directly.
//!
//! Two entry points are provided:
//!
//! - [`check`] drives a live [`nsi_core::NeuralDevice`]: it issues a known
//!   command, captures the [`StimAck`], and validates it against the device's
//!   advertised [`Capabilities`].
//! - [`check_ack`] validates an already-captured `(command, ack, caps)` triple,
//!   so a recorded trace can be re-checked offline.
//!
//! A device that advertises **no** stimulation capability
//! ([`Capabilities::stim`] is `None`) MUST reject every command with
//! [`nsi_core::NsiError::Unsupported`]; that, too, is verified here.
//!
//! [`StimCaps::latency_bound_ns`]: nsi_core::device::StimCaps::latency_bound_ns
//! [`Capabilities`]: nsi_core::Capabilities
//! [`Capabilities::stim`]: nsi_core::Capabilities::stim

use crate::report::{CheckOutcome, Violation};
use nsi_core::frame::SYNC_UNCERTAINTY_UNKNOWN;
use nsi_core::stim::{StimAck, StimCmdKind, StimulationCommand, StimulationCommandHeader, TimingMode};
use nsi_core::{Capabilities, NeuralDevice, NsiError};

/// Issues a single parametric biphasic command against `device` and validates
/// the closed-loop round-trip against the device's advertised capabilities.
///
/// The command is constructed in-line (a small, fixed parametric pulse train at
/// `schedule_ts`, addressed to all channels) so the check is self-contained and
/// allocation-free. The device must already be `open`.
///
/// Behaviour:
///
/// - If the device advertises **no** stim caps, `stimulate` MUST fail with
///   [`NsiError::Unsupported`]; anything else is a violation.
/// - Otherwise the returned [`StimAck`] is validated by [`check_ack`].
#[must_use]
pub fn check(device: &mut dyn NeuralDevice, schedule_ts: u64) -> CheckOutcome {
    // Snapshot the advertised caps before issuing (capabilities() borrows
    // `&self`; clone the small `Option<StimCaps>` so we can keep it across the
    // `&mut self` stimulate call).
    let caps = device.capabilities().clone();

    let mut header = StimulationCommandHeader::zeroed();
    header.cmd_kind = StimCmdKind::ParametricBiphasic as u8;
    header.target_mode = nsi_core::stim::TargetMode::All as u8;
    header.timing_mode = TimingMode::AtTMonoNs as u8;
    header.domain_id = 0;
    header.n_targets = 0;
    header.schedule_ts = schedule_ts;
    header.amplitude_uA = 100;
    header.phase_us = 200;
    header.interphase_us = 50;
    header.period_us = 10_000;
    header.n_pulses = 10;
    let cmd = StimulationCommand::new(&header, &[]);

    let result = device.stimulate(&cmd);

    match (&caps.stim, result) {
        // Acquisition-only device: must refuse, explicitly.
        (None, Ok(_)) => CheckOutcome::pass().with(Violation::new(
            "closed_loop.unsupported_accepted",
            "device advertises no stim caps but accepted a stimulate() call",
        )),
        (None, Err(NsiError::Unsupported(_))) => CheckOutcome::pass(),
        (None, Err(e)) => CheckOutcome::pass().with(Violation::new(
            "closed_loop.unsupported_wrong_error",
            format!("acquisition-only device must reject stim with Unsupported, got {e}"),
        )),

        // Stim-capable device: validate the ack.
        (Some(_), Ok(ack)) => check_ack(&header, &ack, &caps),
        (Some(_), Err(e)) => CheckOutcome::pass().with(Violation::new(
            "closed_loop.rejected",
            format!("stim-capable device rejected a valid command: {e}"),
        )),
    }
}

/// Validates a captured `(command, ack, caps)` triple for closed-loop
/// consistency, without touching a live device.
///
/// Checks, when the device is stim-capable and the command was accepted:
///
/// - the ack's `domain_id` matches the command's `domain_id`;
/// - for a scheduled timing mode ([`TimingMode::AtDeviceTs`] /
///   [`TimingMode::AtTMonoNs`]), the acknowledged `scheduled_ts` does not precede
///   the requested `schedule_ts`, and lands within the advertised
///   [`StimCaps::latency_bound_ns`] of it;
/// - the acknowledged uncertainty is a real bound (not the
///   [`SYNC_UNCERTAINTY_UNKNOWN`] sentinel) for an accepted command.
///
/// [`StimCaps::latency_bound_ns`]: nsi_core::device::StimCaps::latency_bound_ns
#[must_use]
pub fn check_ack(
    header: &StimulationCommandHeader,
    ack: &StimAck,
    caps: &Capabilities,
) -> CheckOutcome {
    let mut outcome = CheckOutcome::pass();

    let Some(stim) = caps.stim.as_ref() else {
        // No stim caps: an accepted ack is itself the contradiction.
        if ack.accepted {
            outcome.push(Violation::new(
                "closed_loop.unsupported_accepted",
                "ack reports accepted=true but the device advertises no stim caps",
            ));
        }
        return outcome;
    };

    if !ack.accepted {
        // A non-accepting ack carries no further closed-loop guarantees.
        return outcome;
    }

    // Domain must round-trip.
    if ack.domain_id != header.domain_id {
        outcome.push(Violation::new(
            "closed_loop.domain_mismatch",
            format!(
                "ack domain {} != command domain {}",
                ack.domain_id, header.domain_id
            ),
        ));
    }

    // Scheduled-timing modes must honour the request within the latency bound.
    match TimingMode::from_u8(header.timing_mode) {
        Some(TimingMode::AtDeviceTs) | Some(TimingMode::AtTMonoNs) => {
            if ack.scheduled_ts < header.schedule_ts {
                outcome.push(Violation::new(
                    "closed_loop.scheduled_before_request",
                    format!(
                        "scheduled_ts {} precedes requested schedule_ts {}",
                        ack.scheduled_ts, header.schedule_ts
                    ),
                ));
            } else {
                let slip = ack.scheduled_ts - header.schedule_ts;
                if slip > stim.latency_bound_ns {
                    outcome.push(Violation::new(
                        "closed_loop.latency_bound",
                        format!(
                            "scheduled {slip} ns after request, exceeding advertised bound {} ns",
                            stim.latency_bound_ns
                        ),
                    ));
                }
            }
        }
        // Immediate / unknown timing carries no schedule-equivalence guarantee.
        _ => {}
    }

    // An accepted command must report a real uncertainty, not "unknown".
    if ack.uncertainty_ns == SYNC_UNCERTAINTY_UNKNOWN {
        outcome.push(Violation::new(
            "closed_loop.uncertainty_unknown",
            "accepted ack reports an unknown uncertainty bound (must be quantified)",
        ));
    }

    outcome
}
