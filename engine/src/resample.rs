//! Streaming resampling to 16 kHz: polyphase windowed-sinc FIR (Kaiser window, ~90 dB),
//! port of `livekit/wakeword/_resample.py`, with state between calls.

use crate::detector::RATE;

const ATTENUATION_DB: f64 = 90.0;
const TRANSITION: f64 = 0.1; // transition band, fraction of the lower Nyquist

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Modified Bessel function of order 0 (series), for the Kaiser window.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    let y = x * x / 4.0;
    loop {
        term *= y / (k * k);
        sum += term;
        if term < sum * 1e-17 {
            return sum;
        }
        k += 1.0;
    }
}

pub struct Resampler {
    up: u64,
    down: u64,
    taps: usize,
    /// bank[p][k]: weight of input i - k for an output at phase p.
    bank: Vec<Vec<f32>>,
    history: Vec<f32>,
    seen: u64,
    done: u64,
    window: Vec<f32>,
}

impl Resampler {
    pub fn new(rate: u32) -> Self {
        let rate = rate as u64;
        let g = gcd(rate, RATE as u64);
        let (up, down) = (RATE as u64 / g, rate / g);
        let nyq = 0.5 / up.max(down) as f64;
        let width = TRANSITION * nyq;
        let beta = 0.1102 * (ATTENUATION_DB - 8.7);
        let n = ((ATTENUATION_DB - 7.95) / (2.285 * 2.0 * std::f64::consts::PI * width)).ceil() as u64 | 1;
        let taps = n.div_ceil(up) as usize;
        let n = taps * up as usize;
        let cutoff = nyq - width / 2.0;
        let i0b = bessel_i0(beta);
        let mut h: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 - (n as f64 - 1.0) / 2.0;
                let x = 2.0 * cutoff * t;
                let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                let r = if n > 1 { 2.0 * i as f64 / (n as f64 - 1.0) - 1.0 } else { 0.0 };
                let kaiser = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
                2.0 * cutoff * sinc * kaiser
            })
            .collect();
        let sum: f64 = h.iter().sum();
        for v in &mut h {
            *v *= up as f64 / sum;
        }
        let bank = (0..up as usize)
            .map(|p| (0..taps).map(|k| h[k * up as usize + p] as f32).collect())
            .collect();
        Resampler {
            up,
            down,
            taps,
            bank,
            history: vec![0.0; taps - 1],
            seen: 0,
            done: 0,
            window: Vec::new(),
        }
    }

    /// Appends to `out` the 16 kHz samples that `audio` completes.
    pub fn process(&mut self, audio: &[f32], out: &mut Vec<f32>) {
        let h = self.taps - 1;
        self.window.clear();
        self.window.extend_from_slice(&self.history);
        self.window.extend_from_slice(audio);
        let base = self.seen as i64 - h as i64; // absolute index of window[0]
        self.seen += audio.len() as u64;
        if self.seen * self.up > 0 {
            let last = (self.seen * self.up - 1) / self.down;
            for m in self.done..=last {
                let i = (m * self.down / self.up) as i64;
                let p = (m * self.down % self.up) as usize;
                let end = (i - base) as usize; // window[end] = input i
                let weights = &self.bank[p];
                let mut acc = 0f32;
                for (k, w) in weights.iter().enumerate() {
                    acc += self.window[end - k] * w;
                }
                out.push(acc);
            }
            self.done = last + 1;
        }
        let n = self.window.len();
        self.history.clear();
        self.history.extend_from_slice(&self.window[n - h..]);
    }
}

/// float in [-1, 1] -> int16, as it arrives through the protocol (exact inverse of `s / 32768`).
pub fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_48k_keeps_amplitude() {
        let mut r = Resampler::new(48_000);
        let x: Vec<f32> = (0..48_000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin()).collect();
        let mut y = Vec::new();
        for block in x.chunks(480) {
            r.process(block, &mut y);
        }
        assert_eq!(y.len(), 16_000);
        let peak = y[8000..].iter().fold(0f32, |a, &b| a.max(b.abs()));
        assert!((peak - 1.0).abs() < 0.01, "peak {peak}");
    }
}
