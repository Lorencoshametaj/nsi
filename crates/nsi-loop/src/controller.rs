//! The closed-loop controller: spike events in, stimulation out, latency measured.

use std::time::Instant;

use nsi_core::device::NeuralDevice;
use nsi_core::error::Result;
use nsi_core::stim::{
    StimCmdKind, StimulationCommand, StimulationCommandHeader, TargetMode, TimingMode,
};
use nsi_dsp::SpikeEvent;

use crate::latency::{LatencyStats, LatencyTracker};
use crate::trigger::TriggerPolicy;

/// The parametric biphasic pulse the loop emits when triggered.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(non_snake_case)]
pub struct StimTemplate {
    /// Per-phase amplitude, microamps.
    pub amplitude_uA: i32,
    /// Phase width, microseconds.
    pub phase_us: u32,
    /// Inter-phase gap, microseconds.
    pub interphase_us: u32,
    /// Inter-pulse period, microseconds.
    pub period_us: u32,
    /// Pulse count (`0` = continuous until stop).
    pub n_pulses: u32,
}

impl Default for StimTemplate {
    fn default() -> Self {
        Self {
            amplitude_uA: 50,
            phase_us: 200,
            interphase_us: 50,
            period_us: 10_000,
            n_pulses: 1,
        }
    }
}

/// How the loop addresses the stimulation it emits when triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StimTargeting {
    /// Stimulate the channel the triggering spike was detected on, encoded as a
    /// single-entry [`TargetMode::ChannelList`] trailer (one little-endian
    /// `u32` channel index).
    SpikingChannel,
    /// Stimulate all channels ([`TargetMode::All`], no trailer).
    AllChannels,
    /// Stimulate a fixed channel regardless of the triggering spike, encoded as
    /// a single-entry [`TargetMode::ChannelList`] trailer.
    FixedChannel(u32),
}

/// Configuration for a [`ClosedLoop`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosedLoopConfig {
    /// What fires the stimulation.
    pub trigger: TriggerPolicy,
    /// The pulse to emit.
    pub template: StimTemplate,
    /// Which channel(s) the emitted command targets.
    pub targeting: StimTargeting,
    /// Loop refractory window in nanoseconds (common timebase): no second
    /// stimulation within this window after a firing. `0` disables it.
    pub refractory_ns: u64,
    /// Reservoir capacity for the latency percentile estimate.
    pub latency_capacity: usize,
}

impl Default for ClosedLoopConfig {
    fn default() -> Self {
        Self {
            trigger: TriggerPolicy::EverySpike,
            template: StimTemplate::default(),
            targeting: StimTargeting::SpikingChannel,
            refractory_ns: 0,
            latency_capacity: 4096,
        }
    }
}

/// A spike-triggered closed-loop stimulation controller.
///
/// Feed spike events via [`on_spike`](ClosedLoop::on_spike) (or a batch via
/// [`on_spikes`](ClosedLoop::on_spikes)); when the trigger fires, the loop
/// builds a parametric biphasic [`StimulationCommand`] and calls the device's
/// [`stimulate`](NeuralDevice::stimulate), timing the round trip. Query
/// [`latency`](ClosedLoop::latency) for the running min/mean/p99.
pub struct ClosedLoop {
    config: ClosedLoopConfig,
    tracker: LatencyTracker,
    /// Spikes accumulated since the last firing (for `SpikeCount`).
    accumulated: u32,
    /// `t_mono_ns` of the last firing + refractory window; `0` = none yet.
    refractory_until: u64,
    /// Total stimulations issued.
    fired: u64,
    /// Total stimulations the device accepted.
    accepted: u64,
}

impl ClosedLoop {
    /// Builds a closed loop from `config`.
    #[must_use]
    pub fn new(config: ClosedLoopConfig) -> Self {
        Self {
            tracker: LatencyTracker::with_capacity(config.latency_capacity),
            config,
            accumulated: 0,
            refractory_until: 0,
            fired: 0,
            accepted: 0,
        }
    }

    /// Total stimulations issued.
    #[inline]
    #[must_use]
    pub fn fired(&self) -> u64 {
        self.fired
    }

    /// Total stimulations the device accepted.
    #[inline]
    #[must_use]
    pub fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Current round-trip latency statistics.
    #[must_use]
    pub fn latency(&self) -> LatencyStats {
        self.tracker.stats()
    }

    /// Processes a batch of spike events, returning the number of stimulations
    /// issued. See [`on_spike`](ClosedLoop::on_spike).
    pub fn on_spikes(
        &mut self,
        events: &[SpikeEvent],
        device: &mut dyn NeuralDevice,
    ) -> Result<u64> {
        let before = self.fired;
        for ev in events {
            self.on_spike(ev, device)?;
        }
        Ok(self.fired - before)
    }

    /// Processes one spike event. If the trigger fires (and the loop is past its
    /// refractory window), issues a stimulation and records the round-trip
    /// latency. Returns `true` if a stimulation was issued.
    ///
    /// A device error from [`stimulate`](NeuralDevice::stimulate) is propagated.
    pub fn on_spike(
        &mut self,
        event: &SpikeEvent,
        device: &mut dyn NeuralDevice,
    ) -> Result<bool> {
        self.accumulated = self.accumulated.saturating_add(1);

        if !self.config.trigger.fires(event, self.accumulated) {
            return Ok(false);
        }
        // Honour the loop refractory window on the common timebase.
        if self.config.refractory_ns > 0
            && event.t_mono_ns != 0
            && event.t_mono_ns < self.refractory_until
        {
            return Ok(false);
        }

        // Encode the target trailer (a single LE-u32 channel index for the
        // channel-list modes; empty for `All`). Held on the stack for the
        // borrow that `StimulationCommand` takes.
        let mut trailer = [0u8; 4];
        let header = self.build_command(event, &mut trailer);
        let trailer_slice: &[u8] = match self.config.targeting {
            StimTargeting::AllChannels => &[],
            StimTargeting::SpikingChannel | StimTargeting::FixedChannel(_) => &trailer,
        };
        let cmd = StimulationCommand::new(&header, trailer_slice);

        let t0 = Instant::now();
        let ack = device.stimulate(&cmd)?;
        let elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        self.tracker.record(elapsed_ns);
        self.fired += 1;
        self.accumulated = 0;
        if ack.accepted {
            self.accepted += 1;
        }
        if self.config.refractory_ns > 0 && event.t_mono_ns != 0 {
            self.refractory_until = event.t_mono_ns + self.config.refractory_ns;
        }
        Ok(true)
    }

    /// Builds the parametric biphasic command header for a triggering spike,
    /// executing immediately. Per [`ClosedLoopConfig::targeting`] this targets
    /// the spike's channel, a fixed channel, or all channels; for the
    /// channel-list modes the chosen channel index is written into `trailer`
    /// as a little-endian `u32`.
    fn build_command(
        &self,
        event: &SpikeEvent,
        trailer: &mut [u8; 4],
    ) -> StimulationCommandHeader {
        let t = &self.config.template;
        let mut h = StimulationCommandHeader::zeroed();
        h.cmd_kind = StimCmdKind::ParametricBiphasic as u8;
        h.timing_mode = TimingMode::Immediate as u8;
        h.schedule_ts = 0;
        match self.config.targeting {
            StimTargeting::AllChannels => {
                h.target_mode = TargetMode::All as u8;
                h.n_targets = 0;
            }
            StimTargeting::SpikingChannel => {
                h.target_mode = TargetMode::ChannelList as u8;
                h.n_targets = 1;
                *trailer = event.channel.to_le_bytes();
            }
            StimTargeting::FixedChannel(ch) => {
                h.target_mode = TargetMode::ChannelList as u8;
                h.n_targets = 1;
                *trailer = ch.to_le_bytes();
            }
        }
        h.amplitude_uA = t.amplitude_uA;
        h.phase_us = t.phase_us;
        h.interphase_us = t.interphase_us;
        h.period_us = t.period_us;
        h.n_pulses = t.n_pulses;
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_core::clock::ClockInfo;
    use nsi_core::device::{Capabilities, DeviceDescriptor, Features, Geometry, StreamConfig};
    use nsi_core::error::NsiError;
    use nsi_core::frame::SYNC_UNCERTAINTY_EXACT;
    use nsi_core::stim::StimAck;
    use nsi_core::version::Version;
    use nsi_dsp::detect::Feature;

    /// A recorded stimulation: the header plus the decoded target channel (if
    /// the command used a single-entry [`TargetMode::ChannelList`]).
    #[derive(Debug, Clone, Copy)]
    struct RecordedStim {
        header: StimulationCommandHeader,
        target_channel: Option<u32>,
    }

    /// A minimal stim-capable device that accepts every command and records
    /// each issued command for inspection.
    struct MockStimDevice {
        descriptor: DeviceDescriptor,
        capabilities: Capabilities,
        calls: u64,
        recorded: Vec<RecordedStim>,
    }

    impl MockStimDevice {
        fn new() -> Self {
            let descriptor = DeviceDescriptor {
                device_id: 1,
                vendor: "test".into(),
                model: "mock".into(),
                serial: "0".into(),
                version: Version::CORE_V0,
                geometry: Geometry::default(),
            };
            let capabilities = Capabilities {
                core_version: Version::CORE_V0,
                max_channels: 4,
                sample_rates_milli_hz: vec![30_000_000],
                dtypes: vec![nsi_core::frame::Dtype::I16],
                stim: Some(nsi_core::device::StimCaps {
                    max_targets: 4,
                    max_amplitude_uA: 1000,
                    arbitrary: false,
                    latency_bound_ns: 1_000_000,
                }),
                clock_sources: vec![],
                features: Features::EMPTY,
                extensions: vec![],
            };
            Self {
                descriptor,
                capabilities,
                calls: 0,
                recorded: Vec::new(),
            }
        }
    }

    impl NeuralDevice for MockStimDevice {
        fn descriptor(&self) -> &DeviceDescriptor {
            &self.descriptor
        }
        fn capabilities(&self) -> &Capabilities {
            &self.capabilities
        }
        fn open(&mut self, _cfg: &StreamConfig) -> Result<()> {
            Ok(())
        }
        fn start(&mut self, _sink: &dyn nsi_core::device::FrameSink) -> Result<()> {
            Ok(())
        }
        fn stop(&mut self) -> Result<()> {
            Ok(())
        }
        fn stimulate(&mut self, cmd: &StimulationCommand<'_>) -> Result<StimAck> {
            self.calls += 1;
            let h = cmd.header();
            if h.cmd_kind().is_none() {
                return Err(NsiError::InvalidArgument("bad cmd"));
            }
            // Decode a single-entry channel-list trailer, if present.
            let target_channel = match (h.target_mode(), h.n_targets) {
                (Some(TargetMode::ChannelList), 1) if cmd.trailer().len() >= 4 => {
                    let t = cmd.trailer();
                    Some(u32::from_le_bytes([t[0], t[1], t[2], t[3]]))
                }
                _ => None,
            };
            self.recorded.push(RecordedStim {
                header: *h,
                target_channel,
            });
            Ok(StimAck {
                accepted: true,
                domain_id: 0,
                scheduled_ts: 0,
                uncertainty_ns: SYNC_UNCERTAINTY_EXACT,
            })
        }
        fn clock(&self) -> ClockInfo {
            ClockInfo {
                domain_id: 0,
                source: nsi_core::clock::ClockSource::DeviceFree,
                nominal_rate_milli_hz: 0,
                est_offset_ns: 0,
                est_drift_ppb: 0,
                uncertainty_ns: SYNC_UNCERTAINTY_EXACT,
            }
        }
    }

    fn ev(ch: u32, amp: f32, t: u64) -> SpikeEvent {
        SpikeEvent {
            channel: ch,
            sample_index: 0,
            t_mono_ns: t,
            feature: Feature { peak_amplitude: amp },
        }
    }

    #[test]
    fn fires_on_every_spike_and_measures_latency() {
        let mut dev = MockStimDevice::new();
        let mut loop_ = ClosedLoop::new(ClosedLoopConfig::default());
        let events = [ev(0, -10.0, 1000), ev(1, -12.0, 2000), ev(0, -8.0, 3000)];
        let n = loop_.on_spikes(&events, &mut dev).unwrap();
        assert_eq!(n, 3);
        assert_eq!(loop_.fired(), 3);
        assert_eq!(loop_.accepted(), 3);
        assert_eq!(dev.calls, 3);
        assert_eq!(loop_.latency().count, 3);
    }

    #[test]
    fn refractory_suppresses_rapid_refire() {
        let mut dev = MockStimDevice::new();
        let cfg = ClosedLoopConfig {
            refractory_ns: 5_000,
            ..ClosedLoopConfig::default()
        };
        let mut loop_ = ClosedLoop::new(cfg);
        // Two spikes 1us apart → second suppressed by 5us refractory.
        loop_.on_spike(&ev(0, -10.0, 1000), &mut dev).unwrap();
        let second = loop_.on_spike(&ev(0, -10.0, 2000), &mut dev).unwrap();
        assert!(!second);
        assert_eq!(loop_.fired(), 1);
    }

    #[test]
    fn default_targets_spiking_channel_with_trailer() {
        let mut dev = MockStimDevice::new();
        let mut loop_ = ClosedLoop::new(ClosedLoopConfig::default());
        loop_.on_spike(&ev(2, -10.0, 1000), &mut dev).unwrap();
        loop_.on_spike(&ev(3, -10.0, 2000), &mut dev).unwrap();
        assert_eq!(dev.recorded.len(), 2);
        // Both emitted as parametric biphasic, channel-list targeting the spike.
        for r in &dev.recorded {
            assert_eq!(r.header.cmd_kind(), Some(StimCmdKind::ParametricBiphasic));
            assert_eq!(r.header.target_mode(), Some(TargetMode::ChannelList));
            assert_eq!(r.header.timing_mode(), Some(TimingMode::Immediate));
            assert_eq!(r.header.n_targets, 1);
            // Template parameters propagate.
            assert_eq!(r.header.amplitude_uA, StimTemplate::default().amplitude_uA);
        }
        assert_eq!(dev.recorded[0].target_channel, Some(2));
        assert_eq!(dev.recorded[1].target_channel, Some(3));
    }

    #[test]
    fn all_channels_emits_no_trailer() {
        let mut dev = MockStimDevice::new();
        let cfg = ClosedLoopConfig {
            targeting: StimTargeting::AllChannels,
            ..ClosedLoopConfig::default()
        };
        let mut loop_ = ClosedLoop::new(cfg);
        loop_.on_spike(&ev(2, -10.0, 1000), &mut dev).unwrap();
        let r = dev.recorded[0];
        assert_eq!(r.header.target_mode(), Some(TargetMode::All));
        assert_eq!(r.header.n_targets, 0);
        assert_eq!(r.target_channel, None);
    }

    #[test]
    fn fixed_channel_overrides_spike_channel() {
        let mut dev = MockStimDevice::new();
        let cfg = ClosedLoopConfig {
            targeting: StimTargeting::FixedChannel(1),
            ..ClosedLoopConfig::default()
        };
        let mut loop_ = ClosedLoop::new(cfg);
        loop_.on_spike(&ev(3, -10.0, 1000), &mut dev).unwrap();
        assert_eq!(dev.recorded[0].target_channel, Some(1));
    }

    #[test]
    fn on_channel_policy_only_fires_for_matching_channel() {
        let mut dev = MockStimDevice::new();
        let cfg = ClosedLoopConfig {
            trigger: TriggerPolicy::OnChannel(1),
            ..ClosedLoopConfig::default()
        };
        let mut loop_ = ClosedLoop::new(cfg);
        let events = [ev(0, -10.0, 1000), ev(1, -10.0, 2000), ev(2, -10.0, 3000)];
        let n = loop_.on_spikes(&events, &mut dev).unwrap();
        assert_eq!(n, 1);
        assert_eq!(dev.recorded[0].target_channel, Some(1));
    }

    #[test]
    fn amplitude_policy_thresholds() {
        let mut dev = MockStimDevice::new();
        let cfg = ClosedLoopConfig {
            trigger: TriggerPolicy::AmplitudeAtLeast(5.0),
            ..ClosedLoopConfig::default()
        };
        let mut loop_ = ClosedLoop::new(cfg);
        let events = [ev(0, -3.0, 1000), ev(0, -7.0, 2000), ev(0, 6.0, 3000)];
        let n = loop_.on_spikes(&events, &mut dev).unwrap();
        assert_eq!(n, 2); // -7 and +6 exceed |5|; -3 does not.
    }

    #[test]
    fn spike_count_policy_fires_every_n_then_resets() {
        let mut dev = MockStimDevice::new();
        let cfg = ClosedLoopConfig {
            trigger: TriggerPolicy::SpikeCount(3),
            ..ClosedLoopConfig::default()
        };
        let mut loop_ = ClosedLoop::new(cfg);
        // 7 spikes → fires at the 3rd and the 6th (accumulator resets on fire).
        for i in 0..7u64 {
            loop_.on_spike(&ev(0, -10.0, (i + 1) * 1000), &mut dev).unwrap();
        }
        assert_eq!(loop_.fired(), 2);
    }

    /// A device that rejects every command (accepted = false) and errors on a
    /// nonsensical one.
    struct RejectingDevice(MockStimDevice);

    impl NeuralDevice for RejectingDevice {
        fn descriptor(&self) -> &DeviceDescriptor {
            self.0.descriptor()
        }
        fn capabilities(&self) -> &Capabilities {
            self.0.capabilities()
        }
        fn open(&mut self, cfg: &StreamConfig) -> Result<()> {
            self.0.open(cfg)
        }
        fn start(&mut self, sink: &dyn nsi_core::device::FrameSink) -> Result<()> {
            self.0.start(sink)
        }
        fn stop(&mut self) -> Result<()> {
            self.0.stop()
        }
        fn stimulate(&mut self, cmd: &StimulationCommand<'_>) -> Result<StimAck> {
            let mut ack = self.0.stimulate(cmd)?;
            ack.accepted = false;
            Ok(ack)
        }
        fn clock(&self) -> ClockInfo {
            self.0.clock()
        }
    }

    #[test]
    fn fired_counts_issued_even_when_device_rejects() {
        let mut dev = RejectingDevice(MockStimDevice::new());
        let mut loop_ = ClosedLoop::new(ClosedLoopConfig::default());
        loop_.on_spike(&ev(0, -10.0, 1000), &mut dev).unwrap();
        loop_.on_spike(&ev(0, -10.0, 2000), &mut dev).unwrap();
        assert_eq!(loop_.fired(), 2);
        assert_eq!(loop_.accepted(), 0);
        assert_eq!(loop_.latency().count, 2); // latency still measured
    }
}
