//! Wake-word detectors and the chain that decides a trigger.
//!
//! - [`Detector`]: any model that gives one score per 80 ms frame.
//! - [`Livekit`]: port of `livekit-wakeword`'s `_Stream` (stateful streaming ONNX model).
//! - [`Cascade`]: an always-on micro model that only wakes the standard model when it suspects (phase F).
//! - [`Trigger`]: ties together detector and threshold/interval rule.

use std::borrow::Cow;
use std::path::Path;
use std::rc::Rc;

use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType, TensorRef, ValueType};

pub const RATE: usize = 16_000;
/// 80 ms at 16 kHz: the model's step.
pub const FRAME: usize = 1280;
/// 2 s of silence: the state every stream starts from (same as in training).
const WARMUP_FRAMES: usize = 25;

fn err<E: std::fmt::Display>(context: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{context}: {e}")
}

/// A model that takes 16 kHz audio (float in [-1, 1], any length) and returns the highest score
/// among the 80 ms frames that this audio completed (0.0 if it completed none).
pub trait Detector {
    fn feed(&mut self, audio: &[f32]) -> Result<f32, String>;
    /// Forgets the audio heard so far (back to the warmed-up state).
    fn reset(&mut self);
}

/// livekit-wakeword streaming model: inputs `chunk` (1, 1280) + state tensors;
/// outputs `score` (the first one) + `<state>_out`. The state starts at zero and is warmed up with
/// silence, as in `livekit/wakeword/model.py`.
pub struct Livekit {
    session: Session,
    /// Names of the state inputs, in model order.
    names: Vec<String>,
    /// For each state input, the name of the output that feeds it back (`<name>_out`).
    outputs: Vec<String>,
    score_name: String,
    state: Vec<Rc<DynValue>>,
    warm: Vec<Rc<DynValue>>,
    pending: Vec<f32>,
}

impl Livekit {
    pub fn open(session: Session, path: &Path) -> Result<Self, String> {
        if !session.inputs().iter().any(|i| i.name() == "chunk") {
            return Err(format!(
                "{} is not a livekit-wakeword streaming model (the 'chunk' input is missing)",
                path.display()
            ));
        }
        let score_name = session
            .outputs()
            .first()
            .ok_or("model has no outputs")?
            .name()
            .to_string();
        let state_outputs: Vec<&str> = session.outputs()[1..].iter().map(|o| o.name()).collect();

        let mut names = Vec::new();
        let mut outputs = Vec::new();
        let mut state = Vec::new();
        for input in session.inputs().iter().filter(|i| i.name() != "chunk") {
            let name = input.name().to_string();
            let output = format!("{name}_out");
            if !state_outputs.contains(&output.as_str()) {
                return Err(format!("state input '{name}' has no output '{output}'"));
            }
            let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
                return Err(format!("input '{name}' is not a tensor"));
            };
            let dims: Vec<i64> = shape.iter().copied().collect();
            if dims.iter().any(|&d| d <= 0) {
                return Err(format!("state input '{name}' needs a fixed shape: {dims:?}"));
            }
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let value = match ty {
                TensorElementType::Int64 => Tensor::from_array((dims, vec![0i64; n]))
                    .map_err(err("create int64 state"))?
                    .into_dyn(),
                TensorElementType::Float32 => Tensor::from_array((dims, vec![0f32; n]))
                    .map_err(err("create float state"))?
                    .into_dyn(),
                other => return Err(format!("state '{name}' has an unsupported type: {other:?}")),
            };
            names.push(name);
            outputs.push(output);
            state.push(Rc::new(value));
        }

        let mut m = Livekit {
            session,
            names,
            outputs,
            score_name,
            state,
            warm: Vec::new(),
            pending: Vec::with_capacity(FRAME),
        };
        let silence = vec![0f32; FRAME];
        for _ in 0..WARMUP_FRAMES {
            m.step(&silence)?;
        }
        m.warm = m.state.clone();
        Ok(m)
    }

    /// One 80 ms step: runs the model and swaps the state for the `<state>_out` outputs.
    fn step(&mut self, frame: &[f32]) -> Result<f32, String> {
        debug_assert_eq!(frame.len(), FRAME);
        let chunk = TensorRef::from_array_view(([1usize, FRAME], frame))
            .map_err(err("create chunk"))?;
        let mut inputs: Vec<(Cow<str>, SessionInputValue)> = Vec::with_capacity(1 + self.names.len());
        inputs.push((Cow::Borrowed("chunk"), chunk.into()));
        for (name, value) in self.names.iter().zip(&self.state) {
            inputs.push((Cow::Borrowed(name.as_str()), (&**value).into()));
        }
        let mut outputs = self.session.run(inputs).map_err(err("run model"))?;
        let score = {
            let v = outputs.get(&self.score_name).ok_or("score output missing")?;
            let (_, data) = v.try_extract_tensor::<f32>().map_err(err("read score"))?;
            *data.first().ok_or("empty score")?
        };
        let mut new = Vec::with_capacity(self.outputs.len());
        for s in &self.outputs {
            new.push(outputs.remove(s).map(Rc::new).ok_or_else(|| format!("output '{s}' missing"))?);
        }
        drop(outputs);
        self.state = new;
        Ok(score)
    }
}

impl Detector for Livekit {
    fn feed(&mut self, mut audio: &[f32]) -> Result<f32, String> {
        let mut best = 0f32;
        while !audio.is_empty() {
            let missing = FRAME - self.pending.len();
            let n = missing.min(audio.len());
            self.pending.extend_from_slice(&audio[..n]);
            audio = &audio[n..];
            if self.pending.len() == FRAME {
                let frame = std::mem::take(&mut self.pending);
                best = best.max(self.step(&frame)?);
                self.pending = frame;
                self.pending.clear();
            }
        }
        Ok(best)
    }

    fn reset(&mut self) {
        self.state = self.warm.clone();
        self.pending.clear();
    }
}

/// Cascade: a light detector (micro model) that is always on, and the standard model woken only
/// when the light one goes above `suspect_threshold`. On waking, the standard model restarts from
/// the warmed-up state and gets the recent history (so it has the context of the wake word), and it
/// stays on for `window` samples after the last suspicion. With no light detector, everything is
/// passed to the standard model.
pub struct Cascade {
    light: Option<Box<dyn Detector>>,
    suspect_threshold: f32,
    standard: Box<dyn Detector>,
    history: Vec<f32>,
    max_history: usize,
    window: usize,
    remaining: usize,
    /// Samples heard, samples with the standard model awake, and how many times it woke up.
    total: u64,
    awake: u64,
    wakes: u64,
}

impl Cascade {
    pub fn standard_only(standard: Box<dyn Detector>) -> Self {
        Cascade {
            light: None,
            suspect_threshold: 0.0,
            standard,
            history: Vec::new(),
            max_history: 0,
            window: 0,
            remaining: 0,
            total: 0,
            awake: 0,
            wakes: 0,
        }
    }

    /// (fraction of the time with the standard model awake, wakes), if there is a micro model.
    pub fn standard_usage(&self) -> Option<(f64, u64)> {
        self.light.as_ref()?;
        Some((self.awake as f64 / self.total.max(1) as f64, self.wakes))
    }

    /// Puts the micro model in front of the standard model (phase F).
    pub fn with_light(self, light: Box<dyn Detector>, suspect_threshold: f32) -> Self {
        self.with_light_window(light, suspect_threshold, 2 * RATE, 2 * RATE)
    }

    /// Same, with the history replayed on waking and the time the standard model stays awake after
    /// the last suspicion given in samples (the VAD cascade uses 1 s and 300 ms, as measured in
    /// vad_bench T5).
    pub fn with_light_window(mut self, light: Box<dyn Detector>, suspect_threshold: f32, history: usize, window: usize) -> Self {
        self.light = Some(light);
        self.suspect_threshold = suspect_threshold;
        self.max_history = history;
        self.window = window;
        self.history = Vec::with_capacity(self.max_history + FRAME);
        self
    }
}

impl Detector for Cascade {
    fn feed(&mut self, audio: &[f32]) -> Result<f32, String> {
        let Some(light) = self.light.as_mut() else {
            return self.standard.feed(audio);
        };
        self.history.extend_from_slice(audio);
        if self.history.len() > self.max_history {
            let extra = self.history.len() - self.max_history;
            self.history.drain(..extra);
        }
        let suspect = light.feed(audio)? >= self.suspect_threshold;
        self.total += audio.len() as u64;
        if self.remaining == 0 && !suspect {
            return Ok(0.0);
        }
        let score = if self.remaining == 0 {
            // waking up: recent context (includes the current audio), cut so that it starts on the
            // 80 ms frame grid of the whole stream; otherwise the model sees frames shifted from the
            // ones it would have seen awake, and its scores change
            self.standard.reset();
            self.wakes += 1;
            let len = self.history.len();
            let skip = (len as u64 + FRAME as u64 - self.total % FRAME as u64) as usize % FRAME;
            self.standard.feed(&self.history[skip.min(len)..])?
        } else {
            self.standard.feed(audio)?
        };
        self.awake += audio.len() as u64;
        self.remaining = if suspect { self.window } else { self.remaining.saturating_sub(audio.len()) };
        Ok(score)
    }

    fn reset(&mut self) {
        if let Some(l) = self.light.as_mut() {
            l.reset();
        }
        self.standard.reset();
        self.history.clear();
        self.remaining = 0;
    }
}

/// Trigger rule: score >= threshold and at least `interval` samples since the last trigger.
/// `strict` reproduces the `pos - last > INTERVAL` of the comparison harness's workers.
pub struct Gate {
    pub threshold: f32,
    pub interval: u64,
    pub strict: bool,
    last: Option<u64>,
    /// Where the score was high too soon after the last trigger.
    muted: Vec<u64>,
}

impl Gate {
    pub fn new(threshold: f32, interval: u64, strict: bool) -> Self {
        Gate { threshold, interval, strict, last: None, muted: Vec::new() }
    }

    pub fn check(&mut self, score: f32, pos: u64) -> bool {
        if score < self.threshold {
            return false;
        }
        let free = match self.last {
            None => true,
            Some(u) if self.strict => pos - u > self.interval,
            Some(u) => pos - u >= self.interval,
        };
        if free {
            self.last = Some(pos);
        } else {
            self.muted.push(pos);
        }
        free
    }

    /// Whether the high score at `pos` is a wake word that starts too soon after the last trigger to be one: the score
    /// had dropped since, for longer than between two frames.
    fn too_soon(&self, pos: u64) -> bool {
        const MS: u64 = RATE as u64 / 1000;
        let (Some(last), Some((&now, before))) = (self.last, self.muted.split_last()) else { return false };
        now == pos && pos > last + 600 * MS && pos > before.last().map_or(last, |&b| b) + 240 * MS
    }

    /// Whether the wake word had just been said before the one that triggers at `pos`, too soon after the trigger at
    /// `last` for one of its own. The score stays high for up to 0.6 s after a wake word, and this one can start 0.5 s
    /// before `pos`. Call it once per trigger: it forgets what came before.
    fn repeated(&mut self, last: Option<u64>, pos: u64) -> bool {
        const MS: u64 = RATE as u64 / 1000;
        let last = last.unwrap_or(0);
        std::mem::take(&mut self.muted).iter().any(|&m| m > last + 600 * MS && m + 500 * MS < pos && m + 1900 * MS > pos)
    }
}

pub struct Detection {
    /// Position (samples at 16 kHz since the start) of the end of the block that triggered.
    pub pos: u64,
    pub score: f32,
    /// "ei luna" said again and again: the command is still to come.
    pub repeated: bool,
}

/// Detector + gate, fed with int16 at 16 kHz.
pub struct Trigger {
    detector: Box<dyn Detector>,
    gate: Gate,
    float: Vec<f32>,
    pos: u64,
    /// Where the last block brought "ei luna", when it was too soon for a detection.
    pub too_soon: Option<u64>,
}

impl Trigger {
    pub fn new(detector: Box<dyn Detector>, gate: Gate) -> Self {
        Trigger { detector, gate, float: Vec::with_capacity(FRAME), pos: 0, too_soon: None }
    }

    /// Processes one block; returns the score (highest among the completed frames) and the
    /// trigger, if there was one.
    pub fn process(&mut self, block: &[i16]) -> Result<(f32, Option<Detection>), String> {
        self.pos += block.len() as u64;
        self.float.clear();
        self.float.extend(block.iter().map(|&s| s as f32 / 32768.0));
        let score = self.detector.feed(&self.float)?;
        let last = self.gate.last;
        let fired = self.gate.check(score, self.pos);
        self.too_soon = (!fired && self.gate.too_soon(self.pos)).then_some(self.pos);
        if !fired {
            return Ok((score, None));
        }
        Ok((score, Some(Detection { pos: self.pos, score, repeated: self.gate.repeated(last, self.pos) })))
    }

    /// The microphone was opened again, or the computer woke up. Both take 2 s or more, which the audio does not
    /// count: the interval since the last trigger is over.
    pub fn reset(&mut self) {
        self.detector.reset();
        self.gate.last = None;
        self.gate.muted.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The score is the last sample.
    struct Last;

    impl Detector for Last {
        fn feed(&mut self, audio: &[f32]) -> Result<f32, String> {
            Ok(audio.last().copied().unwrap_or(0.0))
        }

        fn reset(&mut self) {}
    }

    #[test]
    fn the_interval_holds_until_the_microphone_is_reopened() {
        let mut t = Trigger::new(Box::new(Last), Gate::new(0.45, 2 * RATE as u64, false));
        let fires = |t: &mut Trigger| t.process(&[i16::MAX; RATE / 2]).unwrap().1.is_some();
        assert_eq!([(); 6].map(|_| fires(&mut t)), [true, false, false, false, true, false]);
        t.reset();
        assert_eq!([(); 5].map(|_| fires(&mut t)), [true, false, false, false, true]);
    }

    #[test]
    fn a_wake_word_said_again_and_again_is_known() {
        // tenths of a second with a high score
        let last = |high: &[std::ops::Range<u32>]| {
            let mut t = Trigger::new(Box::new(Last), Gate::new(0.45, 2 * RATE as u64, false));
            let block = |i| [if high.iter().any(|r| r.contains(&i)) { i16::MAX } else { 0 }; RATE / 10];
            let found: Vec<_> = (0..60).filter_map(|i| t.process(&block(i)).unwrap().1).collect();
            (found.len(), found.last().unwrap().repeated)
        };
        assert_eq!(last(&[10..15, 20..25, 30..35]), (2, true));
        assert_eq!(last(&[10..15, 30..35]), (2, false)); // only the end of the first one before it
        assert_eq!(last(&[10..15, 26..32]), (2, false)); // the start of this one was too soon
        assert_eq!(last(&[10..15, 20..25, 50..55]), (2, false)); // long before it
        // each one that comes too soon is told once, and the end of the first one is not another
        let mut t = Trigger::new(Box::new(Last), Gate::new(0.45, 2 * RATE as u64, false));
        let high = |i| [10..15, 20..24, 27..29].iter().any(|r: &std::ops::Range<u64>| r.contains(&i));
        let soon: Vec<_> = (0..40).filter_map(|i| {
            t.process(&[if high(i) { i16::MAX } else { 0 }; RATE / 10]).unwrap();
            t.too_soon.map(|p| p / (RATE as u64 / 10) - 1)
        }).collect();
        assert_eq!(soon, [20, 27]);
    }
}
