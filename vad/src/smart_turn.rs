//! Smart Turn: whether the sentence is finished, from the log-mel features of Whisper.

use std::sync::Arc;

use ort::session::Session;
use ort::value::TensorRef;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::{Probability, RATE, err};

const N_FFT: usize = 400;
const HOP: usize = 160;
const N_MELS: usize = 80;
const N_FREQS: usize = N_FFT / 2 + 1;
pub const TURN_WINDOW: usize = 8 * RATE; // 128 000 samples
pub const N_FRAMES: usize = TURN_WINDOW / HOP; // 800

fn hz_to_mel(hz: f64) -> f64 {
    // Slaney scale (librosa/transformers "slaney"), not HTK
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let logstep = 6.4f64.ln() / 27.0;
    if hz >= min_log_hz { min_log_hz / f_sp + (hz / min_log_hz).ln() / logstep } else { hz / f_sp }
}

fn mel_to_hz(mel: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if mel >= min_log_mel { min_log_hz * ((mel - min_log_mel) * logstep).exp() } else { mel * f_sp }
}

/// Computed in f64 like numpy (np.fft.rfft is double precision): the int8 Smart Turn amplifies
/// differences of 1e-5 in the features into ±0.01 in the probability, which is enough to flip a
/// decision at 0.95.
pub struct WhisperMel {
    /// For each mel band: first FFT bin and the non-zero weights (slaney norm).
    filters: Vec<(usize, Vec<f64>)>,
    window: Vec<f64>,
    fft: Arc<dyn Fft<f64>>,
    buf: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    padded: Vec<f64>,
    power: Vec<f64>,
    log: Vec<f64>,
    /// [80, 800] row-major: the model input
    pub out: Vec<f32>,
}

impl WhisperMel {
    pub fn new() -> Self {
        let fft_freqs: Vec<f64> = (0..N_FREQS).map(|i| i as f64 * RATE as f64 / N_FFT as f64).collect();
        let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(RATE as f64 / 2.0));
        let hz: Vec<f64> = (0..N_MELS + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64)).collect();
        let mut filters = Vec::with_capacity(N_MELS);
        for m in 0..N_MELS {
            let (l, c, r) = (hz[m], hz[m + 1], hz[m + 2]);
            let enorm = 2.0 / (r - l);
            let w: Vec<f64> = fft_freqs
                .iter()
                .map(|&f| (((f - l) / (c - l)).min((r - f) / (r - c))).max(0.0) * enorm)
                .collect();
            let first = w.iter().position(|&v| v > 0.0).unwrap_or(0);
            let last = w.iter().rposition(|&v| v > 0.0).unwrap_or(0);
            filters.push((first, w[first..=last].to_vec()));
        }
        // periodic Hann (window_function(400, "hann") in transformers)
        let window = (0..N_FFT)
            .map(|k| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64).cos())
            .collect();
        let fft = FftPlanner::<f64>::new().plan_fft_forward(N_FFT);
        let scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        WhisperMel {
            filters,
            window,
            fft,
            buf: vec![Complex::default(); N_FFT],
            scratch,
            padded: vec![0.0; TURN_WINDOW + N_FFT],
            power: vec![0.0; N_FREQS],
            log: vec![0.0; N_MELS * N_FRAMES],
            out: vec![0.0; N_MELS * N_FRAMES],
        }
    }

    /// Features of exactly 8 s of audio (zeros on the left when shorter, like the Python side).
    pub fn compute(&mut self, audio: &[f32]) -> &[f32] {
        debug_assert_eq!(audio.len(), TURN_WINDOW);
        // do_normalize: (x - mean) / sqrt(var + 1e-7) over the whole window
        let n = audio.len() as f64;
        let mean = audio.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = audio.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let inv = 1.0 / (var + 1e-7).sqrt();
        let pad = N_FFT / 2;
        for (d, &s) in self.padded[pad..pad + audio.len()].iter_mut().zip(audio) {
            *d = (s as f64 - mean) * inv;
        }
        // reflect padding (center=True, pad_mode="reflect")
        for i in 0..pad {
            self.padded[i] = self.padded[2 * pad - i];
            self.padded[pad + audio.len() + i] = self.padded[pad + audio.len() - 2 - i];
        }
        let mut max = f64::NEG_INFINITY;
        // only the first 800 of the 801 frames: the last one is dropped (log_spec[:, :-1])
        for t in 0..N_FRAMES {
            let start = t * HOP;
            for ((b, &s), &w) in self.buf.iter_mut().zip(&self.padded[start..start + N_FFT]).zip(&self.window) {
                *b = Complex::new(s * w, 0.0);
            }
            self.fft.process_with_scratch(&mut self.buf, &mut self.scratch);
            for (p, c) in self.power.iter_mut().zip(&self.buf[..N_FREQS]) {
                *p = c.re * c.re + c.im * c.im;
            }
            for (m, (first, w)) in self.filters.iter().enumerate() {
                let e: f64 = w.iter().zip(&self.power[*first..]).map(|(a, b)| a * b).sum();
                let v = e.max(1e-10).log10();
                self.log[m * N_FRAMES + t] = v;
                max = max.max(v);
            }
        }
        let floor = max - 8.0;
        for (o, &v) in self.out.iter_mut().zip(&self.log) {
            *o = ((v.max(floor) + 4.0) / 4.0) as f32;
        }
        &self.out
    }
}

pub struct SmartTurn {
    session: Session,
    mel: WhisperMel,
    window: Vec<f32>,
}

impl SmartTurn {
    pub fn open(session: Session) -> Result<Self, String> {
        if !session.inputs().iter().any(|i| i.name() == "input_features") {
            return Err("not a Smart Turn model (input 'input_features' missing)".into());
        }
        Ok(SmartTurn { session, mel: WhisperMel::new(), window: vec![0.0; TURN_WINDOW] })
    }
}

impl Probability for SmartTurn {
    /// P(turn finished) from the audio (the last 8 s are used).
    fn prob(&mut self, audio: &[i16]) -> Result<f32, String> {
        let n = audio.len().min(TURN_WINDOW);
        let (zeros, tail) = self.window.split_at_mut(TURN_WINDOW - n);
        zeros.fill(0.0);
        for (d, &s) in tail.iter_mut().zip(&audio[audio.len() - n..]) {
            *d = s as f32 / 32768.0;
        }
        let feats = self.mel.compute(&self.window);
        if let Some(path) = std::env::var_os("LUNA_DUMP_MEL") {
            // debugging: the last features as raw float32 (parity with WhisperFeatureExtractor)
            let bytes: Vec<u8> = feats.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(path, bytes);
        }
        let input = TensorRef::from_array_view(([1usize, N_MELS, N_FRAMES], feats)).map_err(err("turn input"))?;
        let out = self.session.run(ort::inputs!["input_features" => input]).map_err(err("run smart turn"))?;
        let (_, p) = out["logits"].try_extract_tensor::<f32>().map_err(err("turn output"))?;
        Ok(p[0]) // despite the name, a probability (the sigmoid is inside the model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_filters_match_slaney() {
        let m = WhisperMel::new();
        assert_eq!(m.filters.len(), N_MELS);
        // first band: 0 Hz .. ~57 Hz, peak at bin 1 (40 Hz), slaney norm 2 / (right - left)
        let (first, w) = &m.filters[0];
        assert_eq!(*first, 1);
        assert!(w[0] > 0.0);
    }

    #[test]
    fn mel_of_silence_is_flat() {
        let mut m = WhisperMel::new();
        let out = m.compute(&[0.0; TURN_WINDOW]).to_vec();
        let (lo, hi) = out.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!((hi - lo).abs() < 1e-6, "{lo} {hi}");
        assert!((lo - (-10.0 + 4.0) / 4.0).abs() < 1e-6);
    }
}
