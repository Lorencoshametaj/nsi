//! The trigger policy: decides whether a spike event should fire stimulation.

use nsi_dsp::SpikeEvent;

/// When the closed loop should fire a stimulation command.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TriggerPolicy {
    /// Fire on every spike (subject to the loop's refractory window).
    EverySpike,
    /// Fire only on spikes from the given channel.
    OnChannel(u32),
    /// Fire when the spike's peak amplitude magnitude meets or exceeds the
    /// threshold (counts).
    AmplitudeAtLeast(f32),
    /// Fire after at least `n` spikes have accumulated since the last firing
    /// (rate/burst trigger).
    SpikeCount(u32),
}

impl TriggerPolicy {
    /// Returns `true` if `event` satisfies this policy. `accumulated` is the
    /// number of spikes seen since the last firing (used by
    /// [`TriggerPolicy::SpikeCount`]).
    #[must_use]
    pub fn fires(&self, event: &SpikeEvent, accumulated: u32) -> bool {
        match *self {
            TriggerPolicy::EverySpike => true,
            TriggerPolicy::OnChannel(ch) => event.channel == ch,
            TriggerPolicy::AmplitudeAtLeast(thr) => event.feature.peak_amplitude.abs() >= thr,
            TriggerPolicy::SpikeCount(n) => accumulated >= n,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsi_dsp::detect::Feature;

    fn ev(ch: u32, amp: f32) -> SpikeEvent {
        SpikeEvent {
            channel: ch,
            sample_index: 0,
            t_mono_ns: 0,
            feature: Feature { peak_amplitude: amp },
        }
    }

    #[test]
    fn policies() {
        assert!(TriggerPolicy::EverySpike.fires(&ev(3, -1.0), 1));
        assert!(TriggerPolicy::OnChannel(3).fires(&ev(3, -1.0), 1));
        assert!(!TriggerPolicy::OnChannel(2).fires(&ev(3, -1.0), 1));
        assert!(TriggerPolicy::AmplitudeAtLeast(5.0).fires(&ev(0, -6.0), 1));
        assert!(!TriggerPolicy::AmplitudeAtLeast(5.0).fires(&ev(0, -1.0), 1));
        assert!(TriggerPolicy::SpikeCount(10).fires(&ev(0, 0.0), 10));
        assert!(!TriggerPolicy::SpikeCount(10).fires(&ev(0, 0.0), 9));
    }
}
