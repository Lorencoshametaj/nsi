//! Biquad IIR filtering: Direct-Form-II-Transposed with per-channel state.

/// Normalised biquad coefficients (`a0` divided out): `y = b0*x + b1*x[-1] +
/// b2*x[-2] - a1*y[-1] - a2*y[-2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadCoeffs {
    /// Feed-forward coefficient on the current input.
    pub b0: f32,
    /// Feed-forward coefficient on `x[-1]`.
    pub b1: f32,
    /// Feed-forward coefficient on `x[-2]`.
    pub b2: f32,
    /// Feedback coefficient on `y[-1]`.
    pub a1: f32,
    /// Feedback coefficient on `y[-2]`.
    pub a2: f32,
}

impl BiquadCoeffs {
    /// An identity (pass-through) filter.
    pub const IDENTITY: BiquadCoeffs = BiquadCoeffs {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    /// Designs an RBJ (Audio-EQ-Cookbook) band-pass biquad with constant 0 dB
    /// peak gain, for centre frequency `f0` Hz, quality factor `q`, at sample
    /// rate `fs` Hz.
    #[must_use]
    pub fn bandpass(f0: f64, q: f64, fs: f64) -> Self {
        let w0 = 2.0 * core::f64::consts::PI * f0 / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);

        let b0 = alpha;
        let b1 = 0.0;
        let b2 = -alpha;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        Self {
            b0: (b0 / a0) as f32,
            b1: (b1 / a0) as f32,
            b2: (b2 / a0) as f32,
            a1: (a1 / a0) as f32,
            a2: (a2 / a0) as f32,
        }
    }
}

/// A single Direct-Form-II-Transposed biquad section with its own state.
///
/// DF2T is the numerically preferred topology: only two state registers
/// (`z1`, `z2`) and good behaviour with `f32` coefficients.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    coeffs: BiquadCoeffs,
    z1: f32,
    z2: f32,
}

impl Biquad {
    /// Builds a biquad with the given coefficients and zeroed state.
    #[inline]
    #[must_use]
    pub fn new(coeffs: BiquadCoeffs) -> Self {
        Self {
            coeffs,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Resets the internal state registers to zero (clears filter history).
    #[inline]
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Processes one sample, advancing the state (DF2T recurrence).
    #[inline]
    #[must_use]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let c = &self.coeffs;
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }

    /// Filters `buf` in place (one contiguous channel).
    #[inline]
    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        for x in buf.iter_mut() {
            *x = self.process_sample(*x);
        }
    }
}

/// A per-channel bank of identical-coefficient [`Biquad`]s implementing a
/// streaming band-pass filter. Each channel keeps independent state across
/// chunks, so the filter is continuous over a stream.
#[derive(Debug, Clone)]
pub struct BandpassFilter {
    sections: Vec<Biquad>,
}

impl BandpassFilter {
    /// Builds a bank of `n_channels` band-pass biquads.
    #[must_use]
    pub fn new(n_channels: usize, low_hz: f64, high_hz: f64, fs: f64) -> Self {
        let coeffs = Self::design(low_hz, high_hz, fs);
        Self {
            sections: vec![Biquad::new(coeffs); n_channels],
        }
    }

    /// Designs bandpass coefficients from a `[low_hz, high_hz]` passband by
    /// converting the band edges to a centre frequency + Q.
    #[must_use]
    pub fn design(low_hz: f64, high_hz: f64, fs: f64) -> BiquadCoeffs {
        let f0 = (low_hz * high_hz).sqrt();
        let bw = (high_hz - low_hz).max(1e-9);
        let q = f0 / bw;
        BiquadCoeffs::bandpass(f0, q, fs)
    }

    /// Number of channels in the bank.
    #[inline]
    #[must_use]
    pub fn n_channels(&self) -> usize {
        self.sections.len()
    }

    /// Resets all per-channel state.
    pub fn reset(&mut self) {
        for s in &mut self.sections {
            s.reset();
        }
    }

    /// Filters one channel-major chunk in place: `data[c * n_samples + s]`.
    pub fn process_chunk(&mut self, data: &mut [f32], n_channels: usize, n_samples: usize) {
        for c in 0..n_channels.min(self.sections.len()) {
            let base = c * n_samples;
            self.sections[c].process_in_place(&mut data[base..base + n_samples]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_passes_through() {
        let mut b = Biquad::new(BiquadCoeffs::IDENTITY);
        let mut buf = [1.0, -2.0, 3.0, 0.5];
        let expect = buf;
        b.process_in_place(&mut buf);
        assert_eq!(buf, expect);
    }

    #[test]
    fn bandpass_rejects_dc() {
        // A band-pass should attenuate a constant (DC) input toward zero.
        let mut f = BandpassFilter::new(1, 300.0, 3000.0, 30_000.0);
        let mut buf = vec![1.0f32; 4096];
        f.process_chunk(&mut buf, 1, 4096);
        let tail_energy: f32 = buf[2048..].iter().map(|x| x * x).sum();
        assert!(tail_energy < 1.0, "DC not attenuated: {tail_energy}");
    }

    #[test]
    fn bandpass_passes_centre_band() {
        // A tone inside the passband should retain meaningful energy.
        let fs = 30_000.0f64;
        let f0 = 1000.0f64;
        let n = 4096;
        let mut buf: Vec<f32> = (0..n)
            .map(|i| (2.0 * core::f64::consts::PI * f0 * i as f64 / fs).sin() as f32)
            .collect();
        let mut f = BandpassFilter::new(1, 300.0, 3000.0, fs);
        f.process_chunk(&mut buf, 1, n);
        let tail_energy: f32 = buf[2048..].iter().map(|x| x * x).sum();
        assert!(tail_energy > 10.0, "passband tone lost: {tail_energy}");
    }
}
