//! Common reference: remove the cross-channel **median** per sample (CMR).
//!
//! The classic common-*average* reference (CAR) subtracts the per-sample
//! cross-channel *mean*. On dense arrays with many channels that removes shared
//! noise well, but it has a sharp failure mode on **few** channels with **large**
//! spikes: a spike on one channel pushes the mean by `spike / n_channels`, and
//! that fraction is subtracted back onto *every other* channel at that instant.
//! With only a handful of channels and near-full-scale spikes, the leaked
//! transient is large enough to cross a downstream detector's threshold,
//! manufacturing one false detection on each of the other channels per real
//! spike — a several-fold over-count.
//!
//! The fix is the robust **common-median reference (CMR)**: subtract the
//! per-sample cross-channel *median* instead of the mean. A single channel's
//! spike is an outlier and cannot move the median (it takes more than half the
//! channels spiking simultaneously to shift it), so no spike leaks onto the
//! other channels — while shared noise, which moves all channels together, is
//! still removed. This is the standard robust reference for low-channel-count
//! recordings.

/// Per-sample common-median reference (CMR).
///
/// For each sample index `s`, computes the **median** across all channels and
/// subtracts it from every channel — a robust way to remove shared noise that,
/// unlike the cross-channel mean, is immune to a single channel's large spike
/// leaking onto the others. Allocation-free on the per-chunk path after the
/// first sizing (it reuses an internal scratch buffer of length `n_channels`);
/// operates in place on a channel-major buffer.
#[derive(Debug, Clone, Default)]
pub struct CommonAverageReference {
    /// Reusable scratch holding the `n_channels` values at one sample index,
    /// reordered in place to select the median. Grown once to `n_channels`;
    /// the per-sample path never reallocates.
    scratch: Vec<f32>,
}

impl CommonAverageReference {
    /// Builds a common-median reference (CMR) stage.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            scratch: Vec::new(),
        }
    }

    /// Applies CMR in place to a channel-major chunk: `data[c * n_samples + s]`.
    ///
    /// Subtracts the per-sample cross-channel median from every channel.
    /// No-op when `n_channels == 0`. With a single channel the median equals
    /// that channel's value, so the result is identically zero — matching the
    /// degenerate behaviour of any common reference on one channel.
    pub fn process_chunk(&mut self, data: &mut [f32], n_channels: usize, n_samples: usize) {
        if n_channels == 0 {
            return;
        }
        // Size the scratch once; reused for every sample of every chunk.
        if self.scratch.len() != n_channels {
            self.scratch.resize(n_channels, 0.0);
        }
        for s in 0..n_samples {
            for c in 0..n_channels {
                self.scratch[c] = data[c * n_samples + s];
            }
            let median = median_in_place(&mut self.scratch);
            for c in 0..n_channels {
                data[c * n_samples + s] -= median;
            }
        }
    }
}

/// Returns the median of `buf`, reordering it in place (no allocation). For an
/// even count, returns the lower-middle order statistic (a robust, deterministic
/// choice that avoids averaging two reordered slots — and avoids the mean's
/// spike-leakage). Mirrors the detector's own quickselect median.
fn median_in_place(buf: &mut [f32]) -> f32 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    let mid = (n - 1) / 2;
    select_nth(buf, mid);
    buf[mid]
}

/// In-place quickselect: partitions `buf` so that `buf[k]` holds the `k`-th
/// smallest element. `O(n)` average, no allocation. NaNs sort to the end.
fn select_nth(buf: &mut [f32], k: usize) {
    let mut lo = 0usize;
    let mut hi = buf.len();
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let pivot = median3(buf[lo], buf[mid], buf[hi - 1]);
        let mut lt = lo;
        let mut i = lo;
        let mut gt = hi;
        while i < gt {
            let v = buf[i];
            if less(v, pivot) {
                buf.swap(lt, i);
                lt += 1;
                i += 1;
            } else if less(pivot, v) {
                gt -= 1;
                buf.swap(i, gt);
            } else {
                i += 1;
            }
        }
        if k < lt {
            hi = lt;
        } else if k >= gt {
            lo = gt;
        } else {
            return;
        }
    }
}

/// Total order over `f32` with NaNs sorted last; `less(a, b)` is `a < b`.
#[inline]
fn less(a: f32, b: f32) -> bool {
    match a.partial_cmp(&b) {
        Some(core::cmp::Ordering::Less) => true,
        Some(_) => false,
        None => !a.is_nan() && b.is_nan(),
    }
}

/// Median of three values under the [`less`] order.
#[inline]
fn median3(a: f32, b: f32, c: f32) -> f32 {
    if less(a, b) {
        if less(b, c) {
            b
        } else if less(a, c) {
            c
        } else {
            a
        }
    } else if less(a, c) {
        a
    } else if less(b, c) {
        c
    } else {
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_common_offset() {
        // 3 channels, 2 samples; channel 2 carries signal on top of a shared
        // offset that should be removed. With an odd channel count the median is
        // the middle value.
        let n_ch = 3;
        let n_s = 2;
        // channel-major: ch0=[5,5], ch1=[5,5], ch2=[5+9, 5+3]
        let mut data = vec![5.0, 5.0, 5.0, 5.0, 14.0, 8.0];
        let mut car = CommonAverageReference::new();
        car.process_chunk(&mut data, n_ch, n_s);
        // median at s0 = median(5,5,14) = 5 ; s1 = median(5,5,8) = 5
        assert!((data[0] - (5.0 - 5.0)).abs() < 1e-5); // ch0 s0 -> 0
        assert!((data[4] - (14.0 - 5.0)).abs() < 1e-5); // ch2 s0 -> 9
        assert!((data[5] - (8.0 - 5.0)).abs() < 1e-5); // ch2 s1 -> 3
    }

    #[test]
    fn single_channel_spike_does_not_leak_to_others() {
        // 8 channels. One channel carries a large negative spike at one sample;
        // all others sit at a shared baseline. The CMR must leave the quiet
        // channels at ~0 (no leaked transient), unlike the mean reference which
        // would push each of them by spike / n_channels.
        let n_ch = 8;
        let n_s = 4;
        let baseline = 3.0f32;
        let mut data = vec![baseline; n_ch * n_s];
        // Channel 5, sample 2: a big negative spike.
        data[5 * n_s + 2] = -1000.0;
        let mut car = CommonAverageReference::new();
        car.process_chunk(&mut data, n_ch, n_s);
        // The median across channels at the spike sample is still the baseline
        // (one outlier among 8 cannot move it), so quiet channels go to ~0 and
        // the spiking channel keeps its full deflection relative to baseline.
        for c in 0..n_ch {
            let v = data[c * n_s + 2];
            if c == 5 {
                assert!((v - (-1000.0 - baseline)).abs() < 1e-3, "spike preserved: {v}");
            } else {
                assert!(v.abs() < 1e-3, "no leak onto quiet channel {c}: {v}");
            }
        }
    }

    #[test]
    fn even_channel_count_uses_lower_middle() {
        // 4 channels: median is the lower-middle (2nd) order statistic.
        let n_ch = 4;
        let n_s = 1;
        let mut data = vec![1.0, 2.0, 3.0, 100.0];
        let mut car = CommonAverageReference::new();
        car.process_chunk(&mut data, n_ch, n_s);
        // sorted = [1,2,3,100]; lower-middle index (4-1)/2 = 1 -> 2.0.
        assert!((data[0] - (1.0 - 2.0)).abs() < 1e-5);
        assert!((data[3] - (100.0 - 2.0)).abs() < 1e-5);
    }
}
