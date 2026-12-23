//! Silero VAD: where there is speech.

use ort::session::Session;
use ort::value::TensorRef;

use crate::{Probability, RATE, err};

pub const VAD_HOP: usize = 512;
const VAD_CTX: usize = 64;
/// All-zero blocks in a row that the model still hears (0.5 s): its state forgets the sound before them, which could
/// hide a word right after them.
const ZEROS_HEARD: u32 = 16;
/// All-zero blocks in a row after which [`VadLight`] starts over (1 s).
const ZEROS_FORGET: u32 = 32;

/// How many all-zero blocks came in a row, up to now.
#[derive(Default)]
struct Zeros(u32);

impl Zeros {
    /// Counts one more block; says whether the model has to hear it.
    fn heard(&mut self, block: &[i16]) -> bool {
        self.0 = if block.iter().all(|&s| s == 0) { self.0.saturating_add(1) } else { 0 };
        self.0 <= ZEROS_HEARD
    }
}

pub struct SileroVad {
    session: Session,
    /// [context (64) | block (512)], as float in [-1, 1]
    x: Vec<f32>,
    state: Vec<f32>,
    zeros: Zeros,
    pub calls: u64,
    pub skipped: u64,
    /// debugging: every probability, in order (LUNA_DUMP_VAD)
    pub(crate) trace: Option<Vec<f32>>,
}

impl SileroVad {
    pub fn open(session: Session) -> Result<Self, String> {
        for name in ["input", "state", "sr"] {
            if !session.inputs().iter().any(|i| i.name() == name) {
                return Err(format!("not a Silero VAD model (input '{name}' missing)"));
            }
        }
        Ok(SileroVad {
            session,
            x: vec![0.0; VAD_CTX + VAD_HOP],
            state: vec![0.0; 2 * 128],
            zeros: Zeros::default(),
            calls: 0,
            skipped: 0,
            trace: None,
        })
    }
}

impl Probability for SileroVad {
    fn reset(&mut self) {
        self.x.fill(0.0);
        self.state.fill(0.0);
        self.zeros = Zeros::default();
    }

    /// Speech probability of one 512-sample block.
    fn prob(&mut self, block: &[i16]) -> Result<f32, String> {
        debug_assert_eq!(block.len(), VAD_HOP);
        if !self.zeros.heard(block) {
            // the next block's context is this one (zeros); the recurrent state stays as it was
            self.x[..VAD_CTX].fill(0.0);
            self.skipped += 1;
            if let Some(t) = self.trace.as_mut() {
                t.push(0.0);
            }
            return Ok(0.0);
        }
        for (d, &s) in self.x[VAD_CTX..].iter_mut().zip(block) {
            *d = s as f32 / 32768.0;
        }
        let sr = [RATE as i64];
        let p = {
            let input = TensorRef::from_array_view(([1usize, VAD_CTX + VAD_HOP], &self.x[..]))
                .map_err(err("vad input"))?;
            let state = TensorRef::from_array_view(([2usize, 1, 128], &self.state[..]))
                .map_err(err("vad state"))?;
            let sr = TensorRef::from_array_view(([0usize; 0], &sr[..])).map_err(err("vad sr"))?;
            let out = self
                .session
                .run(ort::inputs!["input" => input, "state" => state, "sr" => sr])
                .map_err(err("run vad"))?;
            let (_, p) = out["output"].try_extract_tensor::<f32>().map_err(err("vad output"))?;
            let (_, st) = out["stateN"].try_extract_tensor::<f32>().map_err(err("vad stateN"))?;
            self.state.copy_from_slice(st);
            if self.zeros.0 > 0 { 0.0 } else { p[0] }
        };
        self.x.copy_within(VAD_HOP.., 0); // the last 64 samples become the next context
        self.calls += 1;
        if let Some(t) = self.trace.as_mut() {
            t.push(p);
        }
        Ok(p)
    }
}

/// Silero as a light detector for a cascade: [`VadLight::feed`] returns the highest speech probability
/// among the 512-sample blocks this audio (float in [-1, 1]) completed. It never gets a trigger to start over from, so
/// 1 s of all-zero blocks does it: after a steady tone the model could stay deaf for minutes.
pub struct VadLight {
    vad: SileroVad,
    pending: Vec<i16>,
}

impl VadLight {
    pub fn new(vad: SileroVad) -> Self {
        VadLight { vad, pending: Vec::with_capacity(VAD_HOP) }
    }
}

impl VadLight {
    pub fn feed(&mut self, mut audio: &[f32]) -> Result<f32, String> {
        let mut best = 0f32;
        while !audio.is_empty() {
            let n = (VAD_HOP - self.pending.len()).min(audio.len());
            self.pending.extend(audio[..n].iter().map(|&v| (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16));
            audio = &audio[n..];
            if self.pending.len() == VAD_HOP {
                best = best.max(self.vad.prob(&self.pending)?);
                if self.vad.zeros.0 == ZEROS_FORGET {
                    self.vad.state.fill(0.0);
                }
                self.pending.clear();
            }
        }
        Ok(best)
    }

    pub fn reset(&mut self) {
        self.vad.reset();
        self.pending.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_hears_only_the_first_zeros() {
        let (mut zeros, silence) = (Zeros::default(), [0; VAD_HOP]);
        let mut click = silence;
        click[VAD_HOP - 1] = -1;
        for sound in [silence, click, click] {
            assert_eq!((zeros.heard(&sound), zeros.0), (true, u32::from(sound == silence)));
        }
        let heard = (0..100).filter(|_| zeros.heard(&silence)).count();
        assert_eq!((heard, zeros.0, zeros.heard(&click)), (ZEROS_HEARD as usize, 100, true));
    }
}
