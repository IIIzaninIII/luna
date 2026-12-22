//! The log-mel features Cohere Transcribe 2 expects (NeMo's recipe): pre-emphasis 0.97, 25 ms Hann window every
//! 10 ms, 128 Slaney mel bands, natural log, and each band brought to zero mean and unit variance over the clip.

use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex};

pub const N_MELS: usize = 128;
pub const HOP: usize = 160;
const N_FFT: usize = 512;
const WINDOW: usize = 400;
const BINS: usize = N_FFT / 2 + 1;
const PREEMPHASIS: f64 = 0.97;

pub struct Mel {
    fft: Arc<dyn Fft<f64>>,
    window: Vec<f64>,
    /// For each band, its first bin and the weights from there.
    bands: Vec<(usize, Vec<f64>)>,
}

impl Default for Mel {
    fn default() -> Self {
        Self::new()
    }
}

impl Mel {
    pub fn new() -> Self {
        let tau = std::f64::consts::TAU;
        Mel {
            fft: FftPlanner::new().plan_fft_forward(N_FFT),
            window: (0..WINDOW).map(|i| 0.5 - 0.5 * (tau * i as f64 / (WINDOW - 1) as f64).cos()).collect(),
            bands: slaney_bands(),
        }
    }

    /// Frames × [`N_MELS`], row by row. Audio shorter than one hop gives no frames.
    pub fn compute(&self, audio: &[i16]) -> Vec<f32> {
        let frames = audio.len() / HOP;
        let sample = |i: isize| -> f64 {
            let at = |i: isize| if i < 0 { 0.0 } else { audio.get(i as usize).map_or(0.0, |&s| s as f64 / 32768.0) };
            // the zeros around the clip stay zero, as they are added after the pre-emphasis
            if i < 0 || i as usize >= audio.len() { 0.0 } else { at(i) - PREEMPHASIS * at(i - 1) }
        };
        let mut mel = vec![0f64; frames * N_MELS];
        let mut buffer = vec![Complex::default(); N_FFT];
        let mut scratch = vec![Complex::default(); self.fft.get_inplace_scratch_len()];
        for (frame, row) in mel.chunks_exact_mut(N_MELS).enumerate() {
            // each window is centred on frame * HOP
            let first = (frame * HOP) as isize - (WINDOW / 2) as isize;
            buffer.fill(Complex::default());
            for (i, w) in self.window.iter().enumerate() {
                buffer[i].re = w * sample(first + i as isize);
            }
            self.fft.process_with_scratch(&mut buffer, &mut scratch);
            for (value, (bin, weights)) in row.iter_mut().zip(&self.bands) {
                let energy: f64 = weights.iter().zip(&buffer[*bin..]).map(|(w, x)| w * x.norm_sqr()).sum();
                *value = (energy + 2f64.powi(-24)).ln();
            }
        }
        if frames > 1 {
            for band in 0..N_MELS {
                let column = || mel.iter().skip(band).step_by(N_MELS);
                let mean = column().sum::<f64>() / frames as f64;
                let variance = column().map(|x| (x - mean).powi(2)).sum::<f64>() / (frames - 1) as f64;
                let std = variance.sqrt() + 1e-5;
                mel.iter_mut().skip(band).step_by(N_MELS).for_each(|x| *x = (*x - mean) / std);
            }
        }
        mel.into_iter().map(|x| x as f32).collect()
    }
}

/// Triangular bands on the Slaney scale (linear up to 1 kHz, logarithmic above), each with unit area.
fn slaney_bands() -> Vec<(usize, Vec<f64>)> {
    const HZ_PER_MEL: f64 = 200.0 / 3.0;
    let log_step = 6.4f64.ln() / 27.0;
    let knee = 1000.0 / HZ_PER_MEL;
    let top = knee + (crate::RATE as f64 / 2.0 / 1000.0).ln() / log_step;
    let hz = |mel: f64| if mel < knee { mel * HZ_PER_MEL } else { 1000.0 * ((mel - knee) * log_step).exp() };
    let edges: Vec<f64> = (0..N_MELS + 2).map(|i| hz(top * i as f64 / (N_MELS + 1) as f64)).collect();
    edges
        .windows(3)
        .map(|e| {
            let weight = |bin: usize| {
                let f = bin as f64 * crate::RATE as f64 / N_FFT as f64;
                ((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1])).max(0.0) * 2.0 / (e[2] - e[0])
            };
            let first = (0..BINS).find(|&b| weight(b) > 0.0).unwrap_or(0);
            (first, (first..BINS).map(weight).take_while(|&w| w > 0.0).collect())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_and_normalization() {
        let audio: Vec<i16> = (0..16_000).map(|i| ((i as f64 * 0.3).sin() * 8000.0 + (i % 97) as f64) as i16).collect();
        let mel = Mel::new().compute(&audio);
        assert_eq!(mel.len(), 100 * N_MELS);
        for band in [0, 40, 127] {
            let column: Vec<f64> = mel.iter().skip(band).step_by(N_MELS).map(|&x| x as f64).collect();
            assert!((column.iter().sum::<f64>() / 100.0).abs() < 1e-3);
            assert!((column.iter().map(|x| x * x).sum::<f64>() / 99.0 - 1.0).abs() < 1e-2);
        }
        assert!(Mel::new().compute(&[0; 100]).is_empty());
    }

    #[test]
    fn a_tone_lights_its_band() {
        // 1 kHz is the knee of the scale; without normalization over time the loudest band must be around it
        let bands = slaney_bands();
        let bin = 1000 * N_FFT / crate::RATE;
        let best = (0..N_MELS).max_by(|&a, &b| {
            let w = |i: usize| bin.checked_sub(bands[i].0).and_then(|k| bands[i].1.get(k)).copied().unwrap_or(0.0);
            w(a).total_cmp(&w(b))
        });
        let centre = best.unwrap() as f64 + 1.0;
        let knee = 15.0 / (15.0 + 8f64.ln() / (6.4f64.ln() / 27.0)) * 129.0;
        assert!((centre - knee).abs() <= 1.0, "{centre} {knee}");
    }
}
