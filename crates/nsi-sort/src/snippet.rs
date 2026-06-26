//! Multi-channel waveform snippet extraction around a detected spike peak.
//!
//! A *snippet* is the band-pass/CAR'd waveform in a fixed window around a
//! detected peak, taken on the detection channel plus a small neighbourhood of
//! channels. Snippets are laid out **channel-major** (`data[ch * window_len +
//! t]`) so they can be compared against [`crate::matcher`] templates with a
//! single flat dot product.
//!
//! Extraction reads from a channel-major `f32` working buffer — exactly the
//! shape [`nsi_dsp::ChunkBuffer`] holds after band-pass + CAR. Because the
//! detector reports the spike's **absolute** sample index while a working
//! buffer only holds one chunk, the extractor keeps a small ring of recent
//! chunks so a window can straddle a chunk boundary; samples outside the
//! retained history are zero-filled (so the snippet length is always exactly
//! `n_channels * window_len`).

/// The sample window taken around a detected peak, in samples relative to the
/// peak (`pre` samples before, `post` samples after, inclusive of the peak).
///
/// The total window length is `pre + post`. The default `-16..+32` window
/// captures the characteristic extracellular trough-to-repolarisation shape at
/// 30 kHz.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnippetWindow {
    /// Samples taken before the peak.
    pub pre: u32,
    /// Samples taken at and after the peak.
    pub post: u32,
}

impl Default for SnippetWindow {
    fn default() -> Self {
        Self { pre: 16, post: 32 }
    }
}

impl SnippetWindow {
    /// Total samples per channel in a snippet (`pre + post`).
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.pre as usize + self.post as usize
    }

    /// Whether the window is empty (`pre + post == 0`).
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }
}

/// One extracted multi-channel waveform snippet.
///
/// `data` is channel-major: the `t`-th sample of the `c`-th *snippet channel*
/// lives at `data[c * window_len + t]`. The snippet channels are the detection
/// channel followed by its neighbours, in the order chosen by the extractor.
#[derive(Debug, Clone, PartialEq)]
pub struct Snippet {
    /// Channel-major waveform (`n_channels * window_len` values).
    pub data: Vec<f32>,
    /// Number of channels captured in this snippet.
    pub n_channels: usize,
    /// Samples-per-channel (the window length).
    pub window_len: usize,
}

impl Snippet {
    /// A zero snippet sized for `(n_channels, window_len)`.
    #[must_use]
    pub fn zeros(n_channels: usize, window_len: usize) -> Self {
        Self {
            data: vec![0.0; n_channels * window_len],
            n_channels,
            window_len,
        }
    }
}

/// Extracts fixed multi-channel snippets from a stream of channel-major chunks.
///
/// The extractor retains a bounded history of the most recent chunks so a
/// window centred near a chunk boundary can still be filled. It is sized once
/// at construction and reuses its scratch on the steady-state path: filling a
/// snippet via [`fill_snippet`](SnippetExtractor::fill_snippet) does not
/// allocate.
#[derive(Debug, Clone)]
pub struct SnippetExtractor {
    n_channels: usize,
    window: SnippetWindow,
    /// How many channels the snippet captures: the detection channel plus
    /// `neighbours` channels on each side (clamped to the channel range).
    neighbours: usize,
    /// Channel-major history ring: `history[buf][c * cap + t]`. Two buffers are
    /// enough for the default window (≤ one chunk of look-back/forward).
    history: Vec<Vec<f32>>,
    /// Absolute sample index of column 0 of each history buffer (`u64::MAX` when
    /// the buffer is unused).
    history_base: Vec<u64>,
    /// Samples-per-channel held in each history buffer.
    history_len: Vec<usize>,
    /// Index of the most recently written history buffer.
    head: usize,
    /// Per-buffer capacity (samples-per-channel); sized to the largest chunk.
    cap: usize,
}

impl SnippetExtractor {
    /// Builds an extractor for `n_channels` channels, capturing `window` around
    /// each peak on the detection channel plus up to `neighbours` adjacent
    /// channels on each side. `max_chunk` is the largest chunk (samples per
    /// channel) the extractor will be fed; it sizes the history ring.
    #[must_use]
    pub fn new(
        n_channels: usize,
        window: SnippetWindow,
        neighbours: usize,
        max_chunk: usize,
    ) -> Self {
        let cap = max_chunk.max(window.len()).max(1);
        const RING: usize = 3;
        Self {
            n_channels,
            window,
            neighbours,
            history: (0..RING).map(|_| vec![0.0; n_channels * cap]).collect(),
            history_base: vec![u64::MAX; RING],
            history_len: vec![0; RING],
            head: 0,
            cap,
        }
    }

    /// The window in effect.
    #[inline]
    #[must_use]
    pub fn window(&self) -> SnippetWindow {
        self.window
    }

    /// Number of channels a produced snippet captures for a detection channel
    /// (the detection channel plus its retained neighbours).
    #[inline]
    #[must_use]
    pub fn snippet_channels(&self) -> usize {
        (2 * self.neighbours + 1).min(self.n_channels)
    }

    /// Resets the retained chunk history.
    pub fn reset(&mut self) {
        for b in &mut self.history_base {
            *b = u64::MAX;
        }
        for l in &mut self.history_len {
            *l = 0;
        }
        self.head = 0;
    }

    /// Records one channel-major chunk into the history ring.
    ///
    /// `data` is `data[c * n_samples + s]` (the layout of
    /// [`nsi_dsp::ChunkBuffer::as_slice`]); `base_index` is the absolute sample
    /// index of column 0. Overwrites the oldest retained buffer.
    pub fn push_chunk(&mut self, data: &[f32], n_samples: usize, base_index: u64) {
        debug_assert!(n_samples <= self.cap, "chunk exceeds extractor capacity");
        let n_samples = n_samples.min(self.cap);
        self.head = (self.head + 1) % self.history.len();
        let buf = &mut self.history[self.head];
        for c in 0..self.n_channels {
            let src = c * n_samples;
            let dst = c * self.cap;
            buf[dst..dst + n_samples].copy_from_slice(&data[src..src + n_samples]);
        }
        self.history_base[self.head] = base_index;
        self.history_len[self.head] = n_samples;
    }

    /// Reads the sample at absolute index `abs` on channel `ch` from the
    /// retained history, or `0.0` if it is outside the retained chunks.
    #[inline]
    fn sample_at(&self, ch: usize, abs: u64) -> f32 {
        for (b, &base) in self.history_base.iter().enumerate() {
            if base == u64::MAX {
                continue;
            }
            let len = self.history_len[b] as u64;
            if abs >= base && abs < base + len {
                let t = (abs - base) as usize;
                return self.history[b][ch * self.cap + t];
            }
        }
        0.0
    }

    /// The set of snippet channels for a detection channel: the detection
    /// channel first, then alternating neighbours, clamped to `[0, n_channels)`.
    fn snippet_channel(&self, det_channel: usize, slot: usize) -> usize {
        if slot == 0 {
            return det_channel.min(self.n_channels.saturating_sub(1));
        }
        // slot 1 -> +1, slot 2 -> -1, slot 3 -> +2, slot 4 -> -2, ...
        let step = slot.div_ceil(2) as isize;
        let signed = if slot % 2 == 1 { step } else { -step };
        let ch = det_channel as isize + signed;
        ch.clamp(0, self.n_channels as isize - 1) as usize
    }

    /// Fills `snippet` with the multi-channel waveform around the peak at
    /// absolute sample index `peak_index` detected on `det_channel`.
    ///
    /// `snippet` must already be sized to `(snippet_channels(), window.len())`
    /// (e.g. via [`Snippet::zeros`]); it is overwritten in place — no allocation
    /// on the steady-state path. Samples outside the retained history are
    /// zero-filled.
    pub fn fill_snippet(&self, det_channel: usize, peak_index: u64, snippet: &mut Snippet) {
        let wl = self.window.len();
        let nsc = self.snippet_channels();
        debug_assert_eq!(snippet.n_channels, nsc);
        debug_assert_eq!(snippet.window_len, wl);
        let pre = self.window.pre as u64;
        let start = peak_index.saturating_sub(pre);
        for slot in 0..nsc {
            let ch = self.snippet_channel(det_channel, slot);
            let row = slot * wl;
            for t in 0..wl {
                snippet.data[row + t] = self.sample_at(ch, start + t as u64);
            }
        }
    }

    /// Convenience: allocate and fill a fresh snippet (not for the hot path).
    #[must_use]
    pub fn extract(&self, det_channel: usize, peak_index: u64) -> Snippet {
        let mut s = Snippet::zeros(self.snippet_channels(), self.window.len());
        self.fill_snippet(det_channel, peak_index, &mut s);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A channel-major chunk where sample(c, s) = c*1000 + s, so we can verify
    /// exact placement after extraction.
    fn ramp_chunk(nch: usize, ns: usize) -> Vec<f32> {
        let mut v = vec![0.0; nch * ns];
        for c in 0..nch {
            for s in 0..ns {
                v[c * ns + s] = (c * 1000 + s) as f32;
            }
        }
        v
    }

    #[test]
    fn extracts_window_on_single_channel_neighbourhood() {
        let nch = 4;
        let ns = 128;
        let win = SnippetWindow { pre: 4, post: 8 };
        let mut ex = SnippetExtractor::new(nch, win, 1, ns);
        let chunk = ramp_chunk(nch, ns);
        ex.push_chunk(&chunk, ns, 0);

        // Peak at absolute index 50 on channel 1. snippet channels = {1, 2, 0}.
        let snip = ex.extract(1, 50);
        assert_eq!(snip.n_channels, 3);
        assert_eq!(snip.window_len, 12);
        // Row 0 = detection channel 1, window starts at 50-4=46.
        for t in 0..12 {
            assert_eq!(snip.data[t], (1000 + 46 + t) as f32);
        }
        // Row 1 = neighbour +1 = channel 2.
        for t in 0..12 {
            assert_eq!(snip.data[12 + t], (2000 + 46 + t) as f32);
        }
        // Row 2 = neighbour -1 = channel 0.
        for t in 0..12 {
            assert_eq!(snip.data[24 + t], (46 + t) as f32);
        }
    }

    #[test]
    fn window_straddles_chunk_boundary() {
        let nch = 2;
        let ns = 64;
        let win = SnippetWindow { pre: 8, post: 8 };
        let mut ex = SnippetExtractor::new(nch, win, 0, ns);
        // Two consecutive chunks; sample(c, abs) = c*10000 + abs.
        let mut c0 = vec![0.0; nch * ns];
        let mut c1 = vec![0.0; nch * ns];
        for c in 0..nch {
            for s in 0..ns {
                c0[c * ns + s] = (c * 10000 + s) as f32;
                c1[c * ns + s] = (c * 10000 + ns + s) as f32;
            }
        }
        ex.push_chunk(&c0, ns, 0);
        ex.push_chunk(&c1, ns, ns as u64);

        // Peak at abs index 64 (first sample of chunk 1); window [56, 72).
        let snip = ex.extract(0, 64);
        for t in 0..16 {
            let abs = 56 + t;
            assert_eq!(snip.data[t], abs as f32, "t={t}");
        }
    }

    #[test]
    fn out_of_history_is_zero_filled() {
        let nch = 1;
        let ns = 32;
        let win = SnippetWindow { pre: 8, post: 8 };
        let mut ex = SnippetExtractor::new(nch, win, 0, ns);
        let chunk = ramp_chunk(nch, ns);
        ex.push_chunk(&chunk, ns, 0);
        // Peak at index 2 → window starts at index 0 minus saturated; the
        // pre-window samples (none here) and any beyond ns are zero.
        let snip = ex.extract(0, 30);
        // window [22, 38): indices 32..38 are beyond the chunk → zero.
        for t in 0..16 {
            let abs = 22 + t;
            let expected = if abs < ns { abs as f32 } else { 0.0 };
            assert_eq!(snip.data[t], expected, "t={t} abs={abs}");
        }
    }

    #[test]
    fn fill_snippet_does_not_allocate_capacity() {
        let nch = 4;
        let ns = 64;
        let win = SnippetWindow::default();
        let mut ex = SnippetExtractor::new(nch, win, 1, ns);
        let chunk = ramp_chunk(nch, ns);
        ex.push_chunk(&chunk, ns, 0);
        let mut snip = Snippet::zeros(ex.snippet_channels(), win.len());
        let cap0 = snip.data.capacity();
        for _ in 0..100 {
            ex.fill_snippet(2, 40, &mut snip);
        }
        assert_eq!(snip.data.capacity(), cap0, "fill must not reallocate");
    }
}
