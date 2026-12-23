//! luna-vad — what happens after the wake word: voice activity (Silero VAD) and end of turn (Smart Turn
//! v3.2) cut the spoken command out of a 16 kHz int16 stream. Born as `turno.rs` of the `luna_engine`
//! wake-word runtime and as the Python prototype `ouvido/` (maquina.py, modelos.py), its parity reference.
//!
//! - [`SileroVad`]: Silero VAD v6.3 (MIT), 512-sample blocks + 64 samples of context; an all-zero
//!   block (the A50 headset's noise gate) counts as probability 0 without running the model.
//! - [`WhisperMel`]: the log-mel features of `WhisperFeatureExtractor(chunk_length=8)` with
//!   `do_normalize=True` (zero mean, unit variance over the 8 s window).
//! - [`SmartTurn`]: Smart Turn v3.2 CPU (BSD-2): P(turn finished) from the last 8 s.
//! - [`Comando`]: the state machine LISTENING → TRIGGERED → RECORDING → command.
//! - [`VadLight`]: Silero as an always-on light detector (e.g. in front of a wake-word model).
//! - [`wav`] and [`resample`]: a minimal mono int16 WAV reader/writer and a streaming resampler to 16 kHz.

pub mod resample;
pub mod wav;

use std::sync::Arc;

use ort::session::Session;
use ort::value::TensorRef;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

/// The sample rate everything runs at.
pub const RATE: usize = 16_000;

fn err<E: std::fmt::Display>(context: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{context}: {e}")
}

const fn ms(v: u32) -> u64 {
    v as u64 * RATE as u64 / 1000
}

/// What [`Comando`] asks of its two models: Silero VAD and Smart Turn, or stand-ins in the tests.
pub trait Probability {
    fn prob(&mut self, audio: &[i16]) -> Result<f32, String>;

    /// Forgets the audio before this moment.
    fn reset(&mut self) {}
}

// ---------------------------------------------------------------- Silero VAD

pub const VAD_HOP: usize = 512;
const VAD_CTX: usize = 64;

pub struct SileroVad {
    session: Session,
    /// [context (64) | block (512)], as float in [-1, 1]
    x: Vec<f32>,
    state: Vec<f32>,
    skip_zeros: bool,
    pub calls: u64,
    pub skipped: u64,
    /// debugging: every probability, in order (LUNA_DUMP_VAD)
    trace: Option<Vec<f32>>,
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
            skip_zeros: true,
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
    }

    /// Speech probability of one 512-sample block.
    fn prob(&mut self, block: &[i16]) -> Result<f32, String> {
        debug_assert_eq!(block.len(), VAD_HOP);
        if self.skip_zeros && block.iter().all(|&s| s == 0) {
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
            p[0]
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
/// among the 512-sample blocks this audio (float in [-1, 1]) completed.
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

// ---------------------------------------------------------------- Whisper log-mel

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

// ---------------------------------------------------------------- Smart Turn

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

// ---------------------------------------------------------------- command state machine

#[derive(Clone, Debug)]
pub struct Params {
    pub threshold: f32,          // VAD: enters speech
    pub neg_threshold: f32,      // VAD: leaves speech (VADIterator hysteresis)
    pub min_speech_ms: u32,      // minimum speech to start the command
    pub pre_roll_ms: u32,        // from the trigger, how far back the VAD starts (warm-up)
    pub word_end_ms: u32,        // silence that ends the "ei luna" still being said at the trigger
    pub run_on_ms: u32,          // speech going on past this after the trigger = run-on command
    pub pad_ms: u32,             // margin after the speech in the WAV
    pub pre_pad_ms: u32,         // margin before the speech in the WAV (with noise the VAD sees the onset late)
    pub turn_pre_ms: u32,        // audio before the speech that Smart Turn sees
    pub min_command_ms: u32,     // a "command" with less speech than this is dropped and the wait goes on
                                 // (bursts of music that the VAD and Smart Turn take for a short command)
    pub wait_s: f32,             // no speech after the trigger → give up (sem_fala)
    pub pause_ms: u32,           // silence that asks Smart Turn
    pub reasks_ms: Vec<u32>,     // further asks in the same pause (Smart Turn moves ±0.05 with the cut)
    pub turn_threshold: f32,     // Smart Turn >= this → end of command
    pub long_silence_ms: u32,    // with no confirmation from Smart Turn, ends after this silence
    // Long speech (a story): every sentence ends complete, so Smart Turn would end it at any pause after a
    // full stop. Past `story_after_s` of speech, the pauses that end it are these, longer ones.
    pub story_after_s: f32,
    pub story_pause_ms: u32,
    pub story_reasks_ms: Vec<u32>,
    pub story_silence_ms: u32,
    pub max_s: f32,              // maximum command length; 0 = no limit (long speech comes in pieces)
    pub piece_s: f32,            // from this long into a piece, a pause of pause_ms cuts it, if speech goes on
    pub piece_max_s: f32,        // with no pause by then, cuts at the quietest block since piece_s
}

impl Default for Params {
    fn default() -> Self {
        Params {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_ms: 100,
            pre_roll_ms: 300,
            word_end_ms: 100,
            run_on_ms: 300,
            pad_ms: 100,
            pre_pad_ms: 300,
            turn_pre_ms: 100,
            min_command_ms: 450,
            wait_s: 4.0,
            pause_ms: 250,
            reasks_ms: vec![500],
            turn_threshold: 0.95,
            long_silence_ms: 2000,
            story_after_s: 6.0,
            story_pause_ms: 1000,
            story_reasks_ms: vec![1500],
            story_silence_ms: 3000,
            max_s: 0.0,
            piece_s: 15.0,
            piece_max_s: 25.0,
        }
    }
}

/// A piece that gets to `piece_max_s` in a silence waits for what comes next, for this long at most.
const PIECE_GRACE_S: f32 = 5.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reason {
    Turn,
    Silence,
    Max,
    NoSpeech,
    NewTrigger,
    /// The audio ended in the middle of the command (see [`Comando::end`]).
    End,
    /// The microphone dropped in the middle of the command.
    Lost,
}

impl Reason {
    /// The JSON value (the protocol's keys and values are Portuguese, like the rest of it).
    pub fn name(self) -> &'static str {
        match self {
            Reason::Turn => "turno",
            Reason::Silence => "silencio",
            Reason::Max => "max",
            Reason::NoSpeech => "sem_fala",
            Reason::NewTrigger => "novo_gatilho",
            Reason::End => "fim",
            Reason::Lost => "microfone",
        }
    }
}

pub struct Cut {
    /// 1 for the first piece of a command (the whole of it when there are no pieces)
    pub part: u32,
    pub start: u64,
    pub end: u64,
    pub decision: u64,
    pub smart_turn: Option<f32>,
    pub audio: Vec<i16>,
}

/// A command shorter than `min_command_ms`, kept aside: speech that follows joins it (it was the first piece
/// of the command); with nothing more for `long_silence_ms` it is delivered as it is (a short command).
struct Pending {
    start: u64,
    turn_start: u64,
    speech_start: u64,
    speech_end: u64,
    reason: Reason,
    smart_turn: Option<f32>,
}

pub enum Event {
    SpeechStart { at: u64 },
    /// A command shorter than `min_command_ms`: kept aside, still waiting (see `Pending`).
    Dropped { start: u64, end: u64 },
    /// `cut` is None for sem_fala / novo_gatilho, and when the audio ends before any speech. With pieces, `cut` is
    /// the last piece.
    Command { reason: Reason, trigger: u64, cut: Option<Cut> },
    /// A piece of a long command that is still going on; the next piece starts where this one ends.
    Partial { trigger: u64, cut: Cut },
}

#[derive(PartialEq)]
enum State {
    Listening,
    Triggered,
    Recording,
}

pub struct Comando<V = SileroVad, T = SmartTurn> {
    vad: V,
    turn: T,
    p: Params,
    ring: Vec<i16>,
    pub pos: u64,
    vad_pos: u64,
    state: State,
    block: Vec<i16>,
    pub turn_asks: u64,
    pub turn_spent: std::time::Duration,
    // per trigger
    trigger: u64,
    speech_run: u32,
    speech_from: u64,
    in_word: bool,
    active: bool,
    start_limit: u64,
    word_silence: u64,
    wait_from: u64,
    // per recording
    start: u64,
    turn_start: u64,
    speech_start: u64,
    pending: Option<Pending>, // a too-short command kept aside (see `finish`)
    piece_start: u64,         // start of the current piece (the command's start until the first cut)
    part: u32,
    quiet: (u64, f32),        // quietest block since piece_s: (its middle, VAD probability)
    pause: Option<(u64, u64)>, // the pause that ends the piece if speech goes on after it: (its middle, its end)
    temp_end: Option<u64>,
    asked: usize,
    last_p: Option<f32>,
}

impl Comando {
    pub fn vad_counts(&self) -> (u64, u64) {
        (self.vad.calls, self.vad.skipped)
    }

    pub fn trace_vad(&mut self) {
        self.vad.trace = Some(Vec::new());
    }

    pub fn take_vad_trace(&mut self) -> Option<Vec<f32>> {
        self.vad.trace.take()
    }
}

impl<V: Probability, T: Probability> Comando<V, T> {
    pub fn new(vad: V, turn: T, p: Params) -> Self {
        // enough audio for the pre-roll plus the longest piece and Smart Turn's 8 s before its end
        let piece = p.piece_max_s + PIECE_GRACE_S;
        let longest = if p.max_s > 0.0 { p.max_s.min(piece) } else { piece };
        let n = ((longest + 10.0) * RATE as f32) as usize;
        Comando {
            vad,
            turn,
            p,
            ring: vec![0; n],
            pos: 0,
            vad_pos: 0,
            state: State::Listening,
            block: vec![0; VAD_HOP],
            turn_asks: 0,
            turn_spent: std::time::Duration::ZERO,
            trigger: 0,
            speech_run: 0,
            speech_from: 0,
            in_word: false,
            active: false,
            start_limit: 0,
            word_silence: 0,
            wait_from: 0,
            start: 0,
            turn_start: 0,
            speech_start: 0,
            pending: None,
            piece_start: 0,
            part: 1,
            quiet: (0, f32::MAX),
            pause: None,
            temp_end: None,
            asked: 0,
            last_p: None,
        }
    }

    /// The audio stops here (it ended, or the microphone dropped and there is a gap): closes the command in
    /// progress, if there is one, with what was already said.
    pub fn end(&mut self, reason: Reason) -> Option<Event> {
        let speech_end = match self.state {
            State::Listening => return None,
            State::Recording => self.temp_end.unwrap_or(self.pos),
            State::Triggered => match self.pending.take() {
                Some(pd) => self.resume(pd),
                None => {
                    self.state = State::Listening;
                    return Some(Event::Command { reason, trigger: self.trigger, cut: None });
                }
            },
        };
        Some(self.deliver(speech_end, self.pos, reason))
    }

    /// "ei luna" detected in the block that ends at `pos`. A trigger in the middle of another one
    /// starts over: the "command" in progress was the wake word said again.
    pub fn trigger(&mut self, pos: u64) -> Result<Vec<Event>, String> {
        let mut ev = Vec::new();
        if self.state != State::Listening {
            ev.push(Event::Command { reason: Reason::NewTrigger, trigger: self.trigger, cut: None });
        }
        self.state = State::Triggered;
        self.vad.reset();
        self.trigger = pos;
        let oldest = (self.pos + RATE as u64).saturating_sub(self.ring.len() as u64);
        self.vad_pos = pos.saturating_sub(ms(self.p.pre_roll_ms)).max(oldest);
        self.speech_run = 0;
        self.in_word = false;
        self.active = false;
        self.start_limit = pos;
        self.word_silence = 0;
        self.wait_from = pos;
        self.pending = None;
        self.run(&mut ev)?;
        Ok(ev)
    }

    pub fn feed(&mut self, block: &[i16]) -> Result<Vec<Event>, String> {
        let n = self.ring.len();
        for (k, &s) in block.iter().enumerate() {
            self.ring[(self.pos as usize + k) % n] = s;
        }
        self.pos += block.len() as u64;
        let mut ev = Vec::new();
        if self.state == State::Listening {
            self.vad_pos = self.pos;
            return Ok(ev);
        }
        self.run(&mut ev)?;
        Ok(ev)
    }

    /// Audio between positions a and b (must still be in the ring).
    fn audio(&self, a: u64, b: u64) -> Vec<i16> {
        let n = self.ring.len() as u64;
        let a = a.max(self.pos.saturating_sub(n));
        (a..b).map(|i| self.ring[(i % n) as usize]).collect()
    }

    fn run(&mut self, ev: &mut Vec<Event>) -> Result<(), String> {
        let h = VAD_HOP as u64;
        let n = self.ring.len() as u64;
        while self.vad_pos + h <= self.pos && self.state != State::Listening {
            let a = self.vad_pos;
            for (k, d) in self.block.iter_mut().enumerate() {
                *d = self.ring[((a + k as u64) % n) as usize];
            }
            let pr = self.vad.prob(&self.block)?;
            self.vad_pos += h;
            if let Some(e) = self.step(pr, a, a + h)? {
                ev.push(e);
            }
        }
        Ok(())
    }

    fn step(&mut self, pr: f32, a: u64, cur: u64) -> Result<Option<Event>, String> {
        let p = &self.p;
        let h = VAD_HOP as u64;
        if self.state == State::Triggered {
            // VAD hysteresis, to know whether speech is going on
            if pr >= p.threshold {
                self.active = true;
            } else if pr < p.neg_threshold {
                self.active = false;
            }
            if cur <= self.trigger {
                self.in_word = self.active; // warm-up (pre-roll): only watches
                return Ok(None);
            }
            if self.in_word {
                if !self.active {
                    self.word_silence += h;
                    if self.word_silence >= ms(p.word_end_ms) {
                        self.in_word = false; // the wake word is over; now waits for the command
                        self.start_limit = cur - self.word_silence;
                    }
                    return Ok(None);
                }
                self.word_silence = 0;
                if cur - self.trigger >= ms(p.run_on_ms) {
                    // run-on sentence: the command has already started
                    self.in_word = false;
                    let t = self.trigger;
                    return Ok(Some(self.begin(t, t))); // the command starts at the trigger, no margin
                }
                return Ok(None);
            }
            if pr >= p.threshold {
                if self.speech_run == 0 {
                    self.speech_from = a;
                }
                self.speech_run += 1;
                if self.speech_run as u64 * h >= ms(p.min_speech_ms) {
                    let (from, limit) = (self.speech_from, self.start_limit);
                    return Ok(Some(self.begin(from, limit)));
                }
            } else {
                self.speech_run = 0;
            }
            let waited = (cur - self.wait_from) as f64 >= p.wait_s as f64 * RATE as f64;
            if self.speech_run == 0 || waited {
                if let Some(pd) = &self.pending {
                    if cur - pd.speech_end >= ms(p.long_silence_ms) || waited {
                        // nothing came after the short piece: it was the command
                        let reason = pd.reason;
                        let pd = self.pending.take().unwrap();
                        let speech_end = self.resume(pd);
                        return Ok(Some(self.deliver(speech_end, cur, reason)));
                    }
                }
            }
            if waited {
                self.state = State::Listening;
                return Ok(Some(Event::Command { reason: Reason::NoSpeech, trigger: self.trigger, cut: None }));
            }
            return Ok(None);
        }

        // Recording
        if p.max_s > 0.0 && (cur - self.start) as f64 >= p.max_s as f64 * RATE as f64 {
            return Ok(Some(self.finish(cur, cur, Reason::Max)));
        }
        let into_piece = (cur - self.piece_start) as f32 / RATE as f32;
        let (long, over) = (into_piece >= p.piece_s.min(p.piece_max_s), into_piece - p.piece_max_s);
        if long && pr < self.quiet.1 {
            self.quiet = (a + h / 2, pr);
        }
        let speech = pr >= p.threshold;
        if speech {
            self.asked = 0;
            if let Some(te) = self.temp_end.take() {
                if long && a - te >= ms(p.pause_ms) {
                    self.pause = Some(((te.max(self.piece_start) + a) / 2, a));
                }
            }
        }
        // where the piece can end: in the last pause or, with none by piece_max_s, at the quietest block
        let place = self.pause.or((over >= 0.0).then_some((self.quiet.0, self.quiet.0 + h / 2)));
        if let Some((at, since)) = place {
            // speech has to go on after it: a click in the last pause of the command is not a piece
            if (speech && cur - since >= ms(p.min_command_ms)) || over >= PIECE_GRACE_S {
                return Ok(Some(self.partial(at)));
            }
        }
        if speech {
            return Ok(None);
        }
        if pr >= p.neg_threshold {
            return Ok(None); // hysteresis zone: stays as it was
        }
        let temp_end = *self.temp_end.get_or_insert(cur - h); // start of the block where speech fell
        let silence = cur - temp_end;
        let story = (temp_end.saturating_sub(self.speech_start)) as f64 >= p.story_after_s as f64 * RATE as f64;
        let (first, reasks, end_ms) = if story {
            (p.story_pause_ms, &p.story_reasks_ms, p.story_silence_ms)
        } else {
            (p.pause_ms, &p.reasks_ms, p.long_silence_ms)
        };
        let marks = 1 + reasks.len();
        let mark = if self.asked == 0 { first } else { reasks.get(self.asked - 1).copied().unwrap_or(u32::MAX) };
        if self.asked < marks {
            if silence >= ms(mark) {
                self.asked += 1;
                self.turn_asks += 1;
                let from = self.turn_start.max(cur.saturating_sub(TURN_WINDOW as u64));
                let audio = self.audio(from, cur);
                let t0 = std::time::Instant::now();
                let q = self.turn.prob(&audio)?;
                self.turn_spent += t0.elapsed();
                self.last_p = Some(q);
                if q >= self.p.turn_threshold {
                    return Ok(Some(self.finish(temp_end, cur, Reason::Turn)));
                }
            }
        }
        if silence >= ms(end_ms) {
            return Ok(Some(self.finish(temp_end, cur, Reason::Silence)));
        }
        Ok(None)
    }

    /// `limit`: neither the WAV nor what Smart Turn sees starts before it (the end of the wake word).
    fn begin(&mut self, speech_from: u64, limit: u64) -> Event {
        self.state = State::Recording;
        self.start = limit.max(speech_from.saturating_sub(ms(self.p.pre_pad_ms)));
        self.turn_start = limit.max(speech_from.saturating_sub(ms(self.p.turn_pre_ms)));
        self.speech_start = speech_from;
        if let Some(pd) = self.pending.take() {
            // the short piece was the start of this command
            (self.start, self.turn_start, self.speech_start) = (pd.start, pd.turn_start, pd.speech_start);
        }
        self.piece_start = self.start;
        self.part = 1;
        (self.quiet, self.pause) = ((0, f32::MAX), None);
        self.temp_end = None;
        self.asked = 0;
        self.last_p = None;
        Event::SpeechStart { at: speech_from }
    }

    fn finish(&mut self, speech_end: u64, decision: u64, reason: Reason) -> Event {
        if reason != Reason::Max && speech_end.saturating_sub(self.speech_start) < ms(self.p.min_command_ms) {
            // too short to be a command (bursts of music pass the VAD and Smart Turn): kept aside, waiting
            self.state = State::Triggered;
            self.speech_run = 0;
            self.in_word = false;
            self.active = false;
            self.start_limit = speech_end;
            self.wait_from = decision;
            self.pending = Some(Pending {
                start: self.start,
                turn_start: self.turn_start,
                speech_start: self.speech_start,
                speech_end,
                reason,
                smart_turn: self.last_p,
            });
            return Event::Dropped { start: self.speech_start, end: speech_end };
        }
        self.deliver(speech_end, decision, reason)
    }

    /// Takes the short command kept aside back as the one in progress; returns where its speech ended.
    fn resume(&mut self, pd: Pending) -> u64 {
        (self.start, self.turn_start, self.speech_start) = (pd.start, pd.turn_start, pd.speech_start);
        (self.piece_start, self.part) = (pd.start, 1);
        self.last_p = pd.smart_turn;
        pd.speech_end
    }

    fn deliver(&mut self, speech_end: u64, decision: u64, reason: Reason) -> Event {
        self.state = State::Listening;
        let end = self.pos.min(speech_end + ms(self.p.pad_ms)).max(self.piece_start);
        let audio = self.audio(self.piece_start, end);
        Event::Command {
            reason,
            trigger: self.trigger,
            cut: Some(Cut { part: self.part, start: self.piece_start, end, decision, smart_turn: self.last_p, audio }),
        }
    }

    /// Delivers the current piece up to `at` and goes on recording from there.
    fn partial(&mut self, at: u64) -> Event {
        let start = self.piece_start;
        let at = at.max(start + 1);
        let cut = Cut { part: self.part, start, end: at, decision: self.vad_pos, smart_turn: None, audio: self.audio(start, at) };
        self.piece_start = at;
        self.part += 1;
        (self.quiet, self.pause) = ((0, f32::MAX), None);
        Event::Partial { trigger: self.trigger, cut }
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

    /// In place of Silero: anything above a murmur is speech.
    struct Loud;

    impl Probability for Loud {
        fn prob(&mut self, block: &[i16]) -> Result<f32, String> {
            Ok(if block.iter().any(|s| s.abs() > 50) { 1.0 } else { 0.0 })
        }
    }

    /// In place of Smart Turn: always the same answer.
    struct Turn(f32);

    impl Probability for Turn {
        fn prob(&mut self, _: &[i16]) -> Result<f32, String> {
            Ok(self.0)
        }
    }

    /// (level, seconds), one after the other. The samples also say where they are, so that a misplaced one shows.
    fn audio(sounds: &[(i16, f32)]) -> Vec<i16> {
        let levels = sounds.iter().flat_map(|&(level, s)| vec![level; (s * RATE as f32) as usize]);
        levels.zip((0..31).cycle()).map(|(level, i)| level + i).collect()
    }

    /// A command that has just been triggered and heard this (see `audio`).
    fn hear(turn: f32, p: Params, sounds: &[(i16, f32)]) -> (Comando<Loud, Turn>, Vec<Event>) {
        let mut cmd = Comando::new(Loud, Turn(turn), p);
        let mut events = cmd.trigger(0).unwrap();
        for block in audio(sounds).chunks(320) {
            events.extend(cmd.feed(block).unwrap());
        }
        (cmd, events)
    }

    /// Where each piece starts and ends, in seconds, with a Smart Turn that never ends the command. Whatever the case,
    /// the pieces are numbered, each starts where the one before ended, and they have the audio that was heard.
    fn pieces(p: Params, sounds: &[(i16, f32)]) -> Vec<(f32, f32)> {
        let (heard, mut out, mut last) = (audio(sounds), Vec::new(), None);
        for e in hear(0.0, p, sounds).1 {
            let (Event::Partial { cut, .. } | Event::Command { cut: Some(cut), .. }) = e else { continue };
            assert_eq!(cut.part as usize, out.len() + 1);
            assert!(last.is_none_or(|end| end == cut.start) && cut.start < cut.end);
            assert!(cut.audio == heard[cut.start as usize..cut.end as usize], "{sounds:?}");
            last = Some(cut.end);
            out.push((s(cut.start), s(cut.end)));
        }
        out
    }

    /// The same to within a block of the VAD.
    #[track_caller]
    fn same(found: &[(f32, f32)], expected: &[(f32, f32)]) {
        let near = |a: f32, b: f32| (a - b).abs() < 0.04;
        let all = found.iter().zip(expected).all(|(f, e)| near(f.0, e.0) && near(f.1, e.1));
        assert!(all && found.len() == expected.len(), "found {found:?}, expected {expected:?}");
    }

    /// Seconds.
    fn s(pos: u64) -> f32 {
        pos as f32 / RATE as f32
    }

    #[test]
    fn the_end_of_the_audio_delivers_what_was_said() {
        // (what was heard, end of what is delivered): speech going on, a pause, and a short command still waiting
        for (sounds, end) in [
            (vec![(0, 1.0), (1000, 1.0)], 2.0),
            (vec![(0, 1.0), (1000, 1.0), (0, 0.2)], 2.1),
            (vec![(0, 1.0), (1000, 0.2), (0, 1.0)], 1.3),
        ] {
            let (mut cmd, events) = hear(1.0, Params::default(), &sounds);
            assert!(!events.iter().any(|e| matches!(e, Event::Command { .. })));
            let Some(Event::Command { reason: Reason::End, cut: Some(cut), .. }) = cmd.end(Reason::End) else { panic!("{sounds:?}") };
            assert!((s(cut.start) - 0.7).abs() < 0.04 && (s(cut.end) - end).abs() < 0.04, "{} {}", s(cut.start), s(cut.end));
            assert_eq!(cut.audio.len() as u64, cut.end - cut.start);
            assert!(cmd.end(Reason::End).is_none()); // only once
        }
    }

    #[test]
    fn a_trigger_with_no_speech_also_ends() {
        let (mut cmd, events) = hear(1.0, Params::default(), &[(0, 1.0)]);
        assert!(events.is_empty());
        assert!(matches!(cmd.end(Reason::Lost), Some(Event::Command { reason: Reason::Lost, cut: None, .. })));
        assert!(cmd.end(Reason::Lost).is_none());
    }

    #[test]
    fn a_piece_ends_in_the_middle_of_a_real_pause() {
        let talk = |pause, then| pieces(Params::default(), &[(1000, 16.0), (0, pause), (1000, then), (0, 4.0)]);
        same(&talk(0.5, 5.0), &[(0.0, 16.25), (16.25, 21.6)]);
        same(&talk(0.128, 5.0), &[(0.0, 21.23)]); // between two words
        same(&talk(0.5, 0.1), &[(0.0, 16.7)]); // a click in the last pause
        // the piece only comes out once speech has gone on for min_command_ms
        for (then, n) in [(0.4, 0), (0.5, 1)] {
            let (_, events) = hear(0.0, Params::default(), &[(1000, 16.0), (0, 0.5), (1000, then)]);
            assert_eq!(events.iter().filter(|e| matches!(e, Event::Partial { .. })).count(), n);
        }
    }

    #[test]
    fn a_piece_that_gets_too_long_in_a_silence_waits_for_it_to_end() {
        let talk = |sounds: &[(i16, f32)]| pieces(Params::default(), sounds);
        // the command was ending: no empty piece after it, even if the time is up right where speech falls
        same(&talk(&[(1000, 24.5), (0, 4.0)]), &[(0.0, 24.6)]);
        same(&talk(&[(1000, 24.992), (0, 4.0)]), &[(0.0, 25.1)]);
        same(&talk(&[(1000, 24.5), (0, 1.5), (1000, 0.1), (0, 4.0)]), &[(0.0, 26.2)]);
        // it was not
        same(&talk(&[(1000, 24.5), (0, 1.5), (1000, 3.0), (0, 4.0)]), &[(0.0, 25.25), (25.25, 29.1)]);
        // with no pause at all, any block since piece_s is as quiet as the others
        same(&talk(&[(1000, 26.0), (0, 4.0)]), &[(0.0, 15.0), (15.0, 26.1)]);
    }

    #[test]
    fn a_piece_waits_at_most_5_s_more() {
        let clicks = [&[(1000, 24.5)], &[(0, 0.8), (1000, 0.1)].repeat(8)[..], &[(0, 4.0)]].concat();
        same(&pieces(Params::default(), &clicks), &[(0.0, 29.4), (29.4, 31.8)]);
        let patient = Params { story_silence_ms: 20_000, ..Params::default() };
        let found = pieces(patient, &[(1000, 24.5), (0, 7.0), (1000, 2.0), (0, 21.0)]);
        same(&found, &[(0.0, 24.5), (24.5, 33.6)]);
        // max_s goes first
        let short = Params { max_s: 28.0, ..Params::default() };
        same(&pieces(short, &[(1000, 24.5), (0, 1.5), (1000, 9.0)]), &[(0.0, 25.25), (25.25, 28.0)]);
    }

    #[test]
    fn every_piece_of_any_speech_has_some_of_it() {
        let mut seed = 1u32;
        let mut random = |n: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as usize % n
        };
        let mut late = 0;
        for _ in 0..40 {
            let mut sounds = vec![(1000, 12.0)];
            for _ in 0..30 {
                sounds.push((0, [0.05, 0.1, 0.2, 0.3, 0.6, 1.2, 2.5][random(7)]));
                sounds.push((1000, [0.05, 0.1, 0.3, 0.5, 1.0, 4.0, 11.0][random(7)]));
            }
            let end = sounds.iter().map(|x| x.1).sum::<f32>() + 0.1;
            sounds.push((0, 4.0));
            let (found, heard) = (pieces(Params::default(), &sounds), audio(&sounds));
            same(&[(found[0].0, found[found.len() - 1].1)], &[(0.0, end)]);
            for (a, b) in found {
                let piece = &heard[(a * RATE as f32) as usize..(b * RATE as f32) as usize];
                assert!(b - a < 30.04 && piece.iter().any(|&x| x >= 1000), "{a} {b} {sounds:?}");
                late += u32::from(b - a > 25.0);
            }
        }
        assert!(late > 0); // some did wait for a silence to end
    }
}
