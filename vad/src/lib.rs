//! luna-vad — what happens after the wake word: voice activity (Silero VAD) and end of turn (Smart Turn
//! v3.2) cut the spoken command out of a 16 kHz int16 stream. Born as `turno.rs` of the `luna_engine`
//! wake-word runtime and as the Python prototype `ouvido/` (maquina.py, modelos.py), its parity reference.
//!
//! - [`SileroVad`]: Silero VAD v6.3 (MIT), 512-sample blocks + 64 samples of context; an all-zero
//!   block (the A50 headset's noise gate) counts as probability 0, and past the first 0.5 s of them
//!   the model does not run.
//! - [`WhisperMel`]: the log-mel features of `WhisperFeatureExtractor(chunk_length=8)` with
//!   `do_normalize=True` (zero mean, unit variance over the 8 s window).
//! - [`SmartTurn`]: Smart Turn v3.2 CPU (BSD-2): P(turn finished) from the last 8 s.
//! - [`Comando`]: the state machine LISTENING → TRIGGERED → RECORDING → command.
//! - [`VadLight`]: Silero as an always-on light detector (e.g. in front of a wake-word model).
//! - [`lines`]: the events as JSON lines, with the WAVs they name.
//! - [`wav`] and [`resample`]: a minimal mono int16 WAV reader/writer and a streaming resampler to 16 kHz.

pub mod lines;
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

fn rms(audio: &[i16]) -> f32 {
    (audio.iter().map(|&s| (s as f32).powi(2)).sum::<f32>() / audio.len() as f32).sqrt()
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
    pub min_speech_ms: u32,      // minimum speech to start the command (in blocks of 32 ms: 100 is really 128)
    pub pre_roll_ms: u32,        // from the trigger, how far back the VAD starts (warm-up)
    pub word_end_ms: u32,        // silence that ends the "ei luna" still being said at the trigger
    pub run_on_ms: u32,          // speech going on past this after the trigger = run-on command
    pub pad_ms: u32,             // margin after the speech in the WAV
    pub pre_pad_ms: u32,         // margin before the speech in the WAV (with noise the VAD sees the onset late)
    pub turn_pre_ms: u32,        // audio before the speech that Smart Turn sees
    pub min_command_ms: u32,     // a "command" with less speech than this is kept aside and the wait goes on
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
    // The people on TV are speech to the VAD too, and would keep the command open. Its own voice is known by how loud
    // it got in the first 3 s: after `far_s` with no speech within `far_db` of that, the command ends.
    pub far_db: f32,             // 0 = never
    pub far_s: f32,              // 0 = never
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
            far_db: 12.0,
            far_s: 5.0,
        }
    }
}

impl Params {
    /// Says which value makes no sense, by the name of its option, if there is one.
    pub fn check(&self) -> Result<(), String> {
        let most = f32::MAX; // not infinity, and not NaN
        for (option, value, from, to) in [
            ("--vad-threshold", self.threshold, 0.01, 1.0),
            ("--turn-threshold", self.turn_threshold, 0.0, most), // above 1: never
            ("--wait-s", self.wait_s, 0.0, most),
            ("--story-after-s", self.story_after_s, 0.0, most),
            ("--max-s", self.max_s, 0.0, most),
            ("--piece-s", self.piece_s, 0.0, most),
            ("--far-db", self.far_db, 0.0, most),
            // the audio of these two stays in memory
            ("--piece-max-s", self.piece_max_s, 1.0, 3600.0),
            ("--far-s", self.far_s, 0.0, 3600.0),
        ] {
            if !(from..=to).contains(&value) {
                let to = if to == most { "up".to_string() } else { format!("to {to}") };
                return Err(format!("{option} {value}: it goes from {from} {to}"));
            }
        }
        Ok(())
    }

    /// Whether the background ends a command.
    fn far(&self) -> bool {
        self.far_db > 0.0 && self.far_s > 0.0
    }
}

/// A piece that gets to `piece_max_s` in a silence waits for what comes next, for this long at most.
const PIECE_GRACE_S: f32 = 5.0;
/// Speech that goes on for this long after the trigger, but not for `run_on_ms`, is a word said right after "ei luna"
/// ("ei luna, pausa"). The end of "luna" itself never got to it: 176 ms at most, in 241 real ones.
const SHORT_RUN_ON: u64 = ms(200);
/// The first seconds of speech, which say how loud the command's voice is.
const VOICE_WINDOW: u64 = ms(3000);
/// What is kept after the last block with that voice, when the background ends the command.
const FAR_TAIL: u64 = ms(2000);
/// Speech that began less than this before the trigger may be only the wake word (up to 1.2 s, in 137 real ones).
const WAKE_WORD: u64 = ms(1300);
/// A command older than this does not go back to waiting: its start has to stay in the ring.
const WAIT_AGAIN: u64 = ms(6000);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reason {
    Turn,
    Silence,
    Max,
    NoSpeech,
    NewTrigger,
    /// Only voices much weaker than the command's for a while (see `Params::far_db`).
    Background,
    /// The audio ended in the middle of the command (see [`Comando::end`]).
    End,
    /// The microphone dropped in the middle of the command, or the computer slept.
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
            Reason::Background => "fundo",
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
    voice: f32,
    near: u64,
    /// It ends in "ei luna": it waits `wait_s` for the rest, as after any trigger.
    waits: bool,
}

pub enum Event {
    SpeechStart { at: u64 },
    /// A command shorter than `min_command_ms`: kept aside, still waiting (see `Pending`).
    Dropped { start: u64, end: u64 },
    /// "ei luna" in the middle of a command: it is a part of it, and nothing is dropped.
    Joined { at: u64 },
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
    words_from: u64,          // where the speech that `min_command_ms` measures starts
    joined: Option<u64>,      // the last "ei luna" in the middle of the command, or a click in the pause after it
    click: Option<u64>,       // where the sound that broke that pause started
    pending: Option<Pending>, // a too-short command kept aside (see `finish`)
    piece_start: u64,         // start of the current piece (the command's start until the first cut)
    part: u32,
    quiet: (u64, f32),        // quietest block since piece_s: (its middle, VAD probability)
    pause: Option<(u64, u64)>, // the pause that ends the piece if speech goes on after it: (its middle, its end)
    temp_end: Option<u64>,
    asked: usize,
    last_p: Option<f32>,
    voice: f32,               // how loud the command's voice is (see `Params::far_db`)
    near: u64,                // the end of the last block with that voice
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
        let far_s = if p.far() { p.far_s } else { 0.0 }; // no piece ends while only the TV speaks
        let piece = p.piece_max_s + PIECE_GRACE_S + far_s;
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
            words_from: 0,
            joined: None,
            click: None,
            pending: None,
            piece_start: 0,
            part: 1,
            quiet: (0, f32::MAX),
            pause: None,
            temp_end: None,
            asked: 0,
            last_p: None,
            voice: 0.0,
            near: 0,
        }
    }

    /// The audio stops here (it ended, or the microphone dropped and there is a gap): closes the command in
    /// progress, if there is one, with what was already said.
    pub fn end(&mut self, reason: Reason) -> Option<Event> {
        let speech_end = match self.state {
            State::Listening => return None,
            State::Recording => self.temp_end.unwrap_or(self.pos),
            State::Triggered => match self.pending.take() {
                Some(pd) => {
                    let speaking = self.in_word || self.speech_run > 0; // not in the command yet
                    let end = self.resume(pd);
                    if speaking { self.pos } else { end }
                }
                None => {
                    self.state = State::Listening;
                    return Some(Event::Command { reason, trigger: self.trigger, cut: None });
                }
            },
        };
        Some(self.deliver(speech_end, self.pos, reason))
    }

    /// "ei luna" detected in the block that ends at `pos`. In the middle of a command it is only a part of it: nothing that
    /// was said is lost. If that was little more than the wake word, or the wake word `repeated`, the command may be
    /// still to come: it waits for it, as after the first trigger. With nothing said yet, it starts over.
    pub fn trigger(&mut self, pos: u64, repeated: bool) -> Result<Vec<Event>, String> {
        let kept = match self.state {
            State::Listening => None,
            State::Triggered => self.pending.take().map(|pd| Pending {
                speech_end: pos,
                reason: Reason::Silence,
                smart_turn: None,
                near: pos,
                waits: true,
                ..pd
            }),
            State::Recording => {
                let short = repeated || pos < self.speech_start + WAKE_WORD;
                if !short || self.part > 1 || pos >= self.start + WAIT_AGAIN {
                    self.joined = Some(pos);
                    self.click = None;
                    self.near = pos; // the user is here, whatever the TV says
                    return Ok(vec![Event::Joined { at: pos }]);
                }
                Some(Pending {
                    start: self.start,
                    turn_start: self.turn_start,
                    speech_start: self.speech_start,
                    speech_end: pos,
                    reason: Reason::Silence,
                    smart_turn: None,
                    voice: self.voice,
                    near: pos,
                    waits: true,
                })
            }
        };
        let mut ev = Vec::new();
        if kept.is_some() {
            ev.push(Event::Joined { at: pos });
        } else if self.state != State::Listening {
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
        self.pending = kept;
        self.run(&mut ev)?;
        Ok(ev)
    }

    /// "ei luna" too soon after the last trigger to be another one (the detector does not fire twice in 2 s). It counts all
    /// the same, in the middle of a command or right after its end, but for the first one being said again.
    pub fn trigger_too_soon(&mut self, pos: u64) -> Result<Vec<Event>, String> {
        let again = self.state == State::Triggered && self.pending.is_none();
        if again { Ok(Vec::new()) } else { self.trigger(pos, false) }
    }

    /// The next audio, in blocks of any length: the events are the same.
    pub fn feed(&mut self, audio: &[i16]) -> Result<Vec<Event>, String> {
        let n = self.ring.len();
        let mut ev = Vec::new();
        // a little at a time: the ring only has the last seconds
        for block in audio.chunks(VAD_HOP) {
            for (k, &s) in block.iter().enumerate() {
                self.ring[(self.pos as usize + k) % n] = s;
            }
            self.pos += block.len() as u64;
            if self.state == State::Listening {
                self.vad_pos = self.pos;
            } else {
                self.run(&mut ev)?;
            }
        }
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
            if self.state == State::Recording && pr >= self.p.threshold {
                self.heard(rms(&self.block), a);
            }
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
                        let end = cur - self.word_silence;
                        self.start_limit = end;
                        if end >= self.trigger + SHORT_RUN_ON {
                            return Ok(Some(self.short_run_on(end)));
                        }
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
            // a word that has just started may be the command: it counts before giving up
            if self.speech_run == 0 {
                if let Some(pd) = &self.pending {
                    if (!pd.waits && cur - pd.speech_end >= ms(p.long_silence_ms)) || waited {
                        // nothing came after the short piece: it was the command
                        let reason = pd.reason;
                        let pd = self.pending.take().unwrap();
                        let speech_end = self.resume(pd);
                        return Ok(Some(self.deliver(speech_end, cur, reason)));
                    }
                }
                if waited {
                    self.state = State::Listening;
                    return Ok(Some(Event::Command { reason: Reason::NoSpeech, trigger: self.trigger, cut: None }));
                }
            }
            return Ok(None);
        }

        // Recording
        let far = p.far();
        if far && !self.temp_end.is_some_and(|te| self.after_wake(te)) && (cur - self.near) as f64 >= p.far_s as f64 * RATE as f64 {
            return Ok(Some(self.finish(cur.min(self.near + FAR_TAIL), cur, Reason::Background)));
        }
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
                self.click = self.after_wake(te).then_some(a);
                if long && a - te >= ms(p.pause_ms) {
                    self.pause = Some(((te.max(self.piece_start) + a) / 2, a));
                }
            }
        }
        // where the piece can end: in the last pause or, with none by piece_max_s, at the quietest block
        let place = self.pause.or((over >= 0.0).then_some((self.quiet.0, self.quiet.0 + h / 2)));
        if let Some((at, since)) = place {
            // speech has to go on after it: a click in the last pause of the command is not a piece...
            let goes_on = (speech && cur - since >= ms(p.min_command_ms)) || over >= PIECE_GRACE_S;
            // ...nor is the TV: it takes the command's own voice, still there in the last second
            if goes_on && (!far || (self.near > since && cur <= self.near + RATE as u64)) {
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
        if self.click.take().is_some_and(|c| temp_end - c < ms(self.p.min_speech_ms)) {
            self.joined = Some(temp_end); // not speech: the pause after "ei luna" goes on
        }
        let silence = cur - temp_end;
        let story = (temp_end.saturating_sub(self.speech_start)) as f64 >= p.story_after_s as f64 * RATE as f64;
        let (first, reasks, end_ms) = if story {
            (p.story_pause_ms, &p.story_reasks_ms, p.story_silence_ms)
        } else {
            (p.pause_ms, &p.reasks_ms, p.long_silence_ms)
        };
        let marks = 1 + reasks.len();
        let mark = if self.asked == 0 { first } else { reasks.get(self.asked - 1).copied().unwrap_or(u32::MAX) };
        // "ei luna" sounds like an end, but the rest may come: a pause right after it is as long as after any trigger
        let after_wake = self.after_wake(temp_end);
        if self.asked < marks && !after_wake {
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
        let end_ms = if after_wake { end_ms.max((p.wait_s * 1000.0) as u32) } else { end_ms };
        if silence >= ms(end_ms) {
            return Ok(Some(self.finish(temp_end, cur, Reason::Silence)));
        }
        Ok(None)
    }

    /// Whether the silence that starts at `temp_end` is the one right after an "ei luna" in the middle of the command.
    fn after_wake(&self, temp_end: u64) -> bool {
        self.joined.is_some_and(|j| temp_end <= j + SHORT_RUN_ON)
    }

    /// `limit`: neither the WAV nor what Smart Turn sees starts before it (the end of the wake word).
    fn begin(&mut self, speech_from: u64, limit: u64) -> Event {
        self.state = State::Recording;
        self.start = limit.max(speech_from.saturating_sub(ms(self.p.pre_pad_ms)));
        self.turn_start = limit.max(speech_from.saturating_sub(ms(self.p.turn_pre_ms)));
        (self.speech_start, self.speech_from, self.words_from) = (speech_from, speech_from, speech_from);
        (self.voice, self.near) = (0.0, speech_from);
        if let Some(pd) = self.pending.take() {
            // the short piece was the start of this command, with its voice: what comes now may be only the TV
            (self.start, self.turn_start, self.speech_start) = (pd.start, pd.turn_start, pd.speech_start);
            (self.voice, self.near) = (pd.voice, pd.near);
            if !pd.waits {
                self.words_from = pd.speech_start;
            }
        }
        let opening = self.audio(speech_from, self.vad_pos);
        self.heard(opening.chunks_exact(VAD_HOP).map(rms).fold(0.0, f32::max), speech_from);
        self.piece_start = self.start;
        self.part = 1;
        (self.quiet, self.pause) = ((0, f32::MAX), None);
        self.temp_end = None;
        self.asked = 0;
        self.last_p = None;
        Event::SpeechStart { at: speech_from }
    }

    /// There was speech, this loud, from `a` to `vad_pos`.
    fn heard(&mut self, level: f32, a: u64) {
        if a < self.speech_from + VOICE_WINDOW {
            self.voice = self.voice.max(level);
        }
        if level >= self.voice * 10f32.powf(-self.p.far_db / 20.0) {
            self.near = self.vad_pos;
        }
    }

    /// A word right after "ei luna", up to `end`: a command, kept aside if it is a short one.
    fn short_run_on(&mut self, end: u64) -> Event {
        let start = self.trigger;
        if end - start >= ms(self.p.min_command_ms) {
            let event = self.begin(start, start);
            self.temp_end = Some(end);
            return event;
        }
        let voice = self.audio(start, end).chunks(VAD_HOP).map(rms).fold(0.0, f32::max);
        self.wait_from = self.vad_pos;
        // what was said before this "ei luna" is still the start of the command
        let before = self.pending.take();
        let (from, turn_start, speech_start) = before.map_or((start, start, start), |b| (b.start, b.turn_start, b.speech_start));
        self.pending = Some(Pending {
            start: from,
            turn_start,
            speech_start,
            speech_end: end,
            reason: Reason::Silence,
            smart_turn: None,
            voice,
            near: end,
            waits: false,
        });
        Event::Dropped { start, end }
    }

    fn finish(&mut self, speech_end: u64, decision: u64, reason: Reason) -> Event {
        let waits = !matches!(reason, Reason::Max | Reason::Background);
        if waits && speech_end.saturating_sub(self.words_from) < ms(self.p.min_command_ms) {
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
                voice: self.voice,
                near: self.near,
                waits: self.words_from != self.speech_start, // a burst after "ei luna": the rest may still come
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
        let end = decision.min(speech_end + ms(self.p.pad_ms)).max(self.piece_start);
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

    /// In place of Silero: anything above a murmur is speech, but for a bang.
    struct Loud;

    const BANG: i16 = 30_000;

    impl Probability for Loud {
        fn prob(&mut self, block: &[i16]) -> Result<f32, String> {
            let peak = block.iter().map(|s| s.abs()).max().unwrap();
            Ok(if (51..BANG).contains(&peak) { 1.0 } else { 0.0 })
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
        let events = hear_next(&mut cmd, sounds);
        (cmd, events)
    }

    /// The same after another command.
    fn hear_next<V: Probability, T: Probability>(cmd: &mut Comando<V, T>, sounds: &[(i16, f32)]) -> Vec<Event> {
        let mut events = cmd.trigger(cmd.pos, false).unwrap();
        for block in audio(sounds).chunks(320) {
            events.extend(cmd.feed(block).unwrap());
        }
        events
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
    fn blocks_of_any_length_give_the_same_events() {
        // more than the ring holds, with pieces, a short command and an end in the middle of a block of the VAD
        let sounds = [(0, 1.0), (1000, 0.3), (0, 0.7), (1000, 40.0), (0, 0.5), (1000, 9.01)];
        let heard = audio(&sounds);
        let events = |block: usize, max_s: f32| {
            let mut cmd = Comando::new(Loud, Turn(1.0), Params { max_s, ..Params::default() });
            let mut events = cmd.trigger(0, false).unwrap();
            for b in heard.chunks(block) {
                events.extend(cmd.feed(b).unwrap());
            }
            events.extend(cmd.end(Reason::End));
            let mut all = Vec::new();
            for e in events {
                all.push(match e {
                    Event::SpeechStart { at } => (0, at, 0, 0),
                    Event::Dropped { start, end } => (1, start, end, 0),
                    Event::Partial { cut: c, .. } | Event::Command { cut: Some(c), .. } => {
                        assert!(c.audio == heard[c.start as usize..c.end as usize], "blocks of {block}");
                        (2, c.start, c.end, c.decision)
                    }
                    Event::Command { .. } | Event::Joined { .. } => panic!(),
                });
            }
            all
        };
        for max_s in [0.0, 8.0, 45.0] {
            let of_20_ms = events(320, max_s);
            assert!(of_20_ms.len() >= 4);
            for block in [1, 100, 512, 1280, 16_000, heard.len()] {
                assert_eq!(events(block, max_s), of_20_ms, "blocks of {block}");
            }
        }
    }

    /// In place of Smart Turn: these answers, and then 0. Keeps how many seconds of audio it got each time.
    struct Answers(Vec<f32>, Vec<f32>);

    impl Probability for Answers {
        fn prob(&mut self, audio: &[i16]) -> Result<f32, String> {
            self.1.push(s(audio.len() as u64));
            Ok(self.0.get(self.1.len() - 1).copied().unwrap_or(0.0))
        }
    }

    #[test]
    fn smart_turn_is_asked_in_every_pause() {
        // (answers, what is heard after 1 s of silence, seconds of audio in each ask, reason, end, decision)
        for (answers, sounds, asks, reason, end, decision) in [
            (vec![], vec![(1000, 1.0)], vec![1.38, 1.64], Reason::Silence, 2.1, 4.02),
            (vec![0.949, 0.95], vec![(1000, 1.0)], vec![1.38, 1.64], Reason::Turn, 2.1, 2.52),
            (vec![1.0], vec![(1000, 1.0)], vec![1.38], Reason::Turn, 2.1, 2.27),
            // speech that comes back starts the pause over
            (vec![], vec![(1000, 1.0), (0, 0.4), (1000, 1.0)], vec![1.38, 2.79, 3.04], Reason::Silence, 3.5, 5.42),
            // past 6 s of speech it is a story, with longer pauses; Smart Turn gets the last 8 s
            (vec![], vec![(1000, 7.0)], vec![8.0, 8.0], Reason::Silence, 8.1, 11.02),
            (vec![1.0], vec![(1000, 7.0)], vec![8.0], Reason::Turn, 8.1, 9.02),
        ] {
            let mut cmd = Comando::new(Loud, Answers(answers, Vec::new()), Params::default());
            let events = hear_next(&mut cmd, &[&[(0, 1.0)], &sounds[..], &[(0, 5.0)]].concat());
            let [Event::SpeechStart { .. }, Event::Command { reason: r, cut: Some(c), .. }] = &events[..] else { panic!("{sounds:?}") };
            assert_eq!(*r, reason, "{sounds:?}");
            same(&[(s(c.start), s(c.end)), (0.0, s(c.decision))], &[(0.7, end), (0.0, decision)]);
            let pairs = |v: &[f32]| v.iter().map(|&x| (x, 0.0)).collect::<Vec<_>>();
            same(&pairs(&cmd.turn.1), &pairs(&asks));
        }
    }

    #[test]
    fn a_short_command_waits_for_more_speech() {
        let last = |sounds: &[(i16, f32)]| {
            let (_, events) = hear(1.0, Params::default(), sounds);
            let short = events.iter().filter(|e| matches!(e, Event::Dropped { .. })).count();
            let Some(Event::Command { reason, cut, .. }) = events.last() else { panic!("{sounds:?}") };
            (short, *reason, cut.as_ref().map(|c| (s(c.start), s(c.end))))
        };
        let (short, reason, cut) = last(&[(0, 1.0), (1000, 0.3), (0, 1.0), (1000, 1.0), (0, 2.0)]);
        assert_eq!((short, reason), (1, Reason::Turn));
        same(&[cut.unwrap()], &[(0.7, 3.4)]);
        let (short, reason, cut) = last(&[(0, 1.0), (1000, 0.3), (0, 3.0)]); // nothing more: it was the command
        assert_eq!((short, reason), (1, Reason::Turn));
        same(&[cut.unwrap()], &[(0.7, 1.4)]);
        // less than min_speech_ms is not even that
        assert_eq!(last(&[(0, 1.0), (1000, 0.05), (0, 4.0)]), (0, Reason::NoSpeech, None));
    }

    #[test]
    fn a_trigger_never_drops_what_was_said() {
        // in the middle of a sentence, after a pause, and with a TV that does not stop
        for sounds in [
            vec![(0, 1.0), (1000, 2.0)],
            vec![(0, 1.0), (1000, 2.0), (0, 1.5), (1000, 0.8)],
            vec![(0, 1.0), (1000, 1.0), (300, 2.0), (1000, 0.8)],
        ] {
            let (mut cmd, _) = hear(0.0, Params::default(), &sounds);
            cmd.turn.0 = 1.0;
            let from = cmd.pos;
            let events = hear_next(&mut cmd, &[(1000, 1.0), (0, 1.0)]);
            let [Event::Joined { at }, Event::Command { reason: Reason::Turn, trigger: 0, cut: Some(c) }] = &events[..]
            else { panic!("{sounds:?}") };
            assert_eq!(*at, from);
            same(&[(s(c.start), s(c.end - from))], &[(0.7, 1.1)]);
            // a pause right after it does not end the command either
            let (mut cmd, _) = hear(0.0, Params::default(), &sounds);
            cmd.turn.0 = 1.0;
            let events = hear_next(&mut cmd, &[(0, 3.5), (1000, 1.0), (0, 1.5)]);
            let [Event::Joined { .. }, Event::Command { reason: Reason::Turn, cut: Some(c), .. }] = &events[..] else { panic!("{sounds:?}") };
            same(&[(s(c.start), s(c.end - from))], &[(0.7, 4.6)]);
            // nor with a click in it
            let (mut cmd, _) = hear(0.0, Params::default(), &sounds);
            cmd.turn.0 = 1.0;
            let events = hear_next(&mut cmd, &[(0, 1.0), (1000, 0.05), (0, 2.5), (1000, 1.0), (0, 1.5)]);
            let [Event::Joined { .. }, Event::Command { reason: Reason::Turn, cut: Some(c), .. }] = &events[..] else { panic!("{sounds:?}") };
            same(&[(s(c.start), s(c.end - from))], &[(0.7, 4.65)]);
        }
    }

    #[test]
    fn a_wake_word_in_a_command_waits_for_the_rest() {
        // a short start, a shorter one kept aside, and the wake word said again and again
        for (turn, sounds, repeated) in [
            (0.0, vec![(0, 1.0), (1000, 1.2)], false),
            (1.0, vec![(0, 1.0), (1000, 0.3), (0, 1.0)], false),
            (0.0, vec![(0, 1.0), (1000, 2.0)], true),
        ] {
            // a pause of 3 s, a word or a burst of music right after it: the rest still comes
            for rest in [vec![(0, 3.0)], vec![(1000, 0.25), (0, 1.0)], vec![(0, 1.0), (1000, 0.3), (0, 3.0)]] {
                let (mut cmd, _) = hear(turn, Params::default(), &sounds);
                cmd.turn.0 = 1.0;
                let from = cmd.pos;
                let mut events = cmd.trigger(from, repeated).unwrap();
                events.extend(cmd.feed(&audio(&[&rest[..], &[(1000, 1.0), (0, 1.5)]].concat())).unwrap());
                assert!(matches!(events[0], Event::Joined { .. }), "{sounds:?} {rest:?}");
                let commands: Vec<_> = events.iter().filter_map(|e| match e {
                    Event::Command { cut, .. } => cut.as_ref(),
                    _ => None,
                }).collect();
                let [c] = commands[..] else { panic!("{sounds:?} {rest:?}") };
                let rest: f32 = rest.iter().map(|r| r.1).sum();
                same(&[(s(c.start), s(c.end - from))], &[(0.7, rest + 1.1)]);
            }
            // nothing more: what was said is delivered
            let (mut cmd, _) = hear(turn, Params::default(), &sounds);
            let mut events = cmd.trigger(cmd.pos, repeated).unwrap();
            events.extend(cmd.feed(&audio(&[(0, 5.0)])).unwrap());
            assert!(matches!(events[..], [Event::Joined { .. }, Event::Command { reason: Reason::Silence, cut: Some(_), .. }]));
        }
        // the audio ends right after it, with the user still speaking
        let (mut cmd, _) = hear(0.0, Params::default(), &[(0, 1.0), (1000, 1.2)]);
        cmd.trigger(cmd.pos, false).unwrap();
        cmd.feed(&audio(&[(1000, 0.25)])).unwrap();
        let Some(Event::Command { cut: Some(c), .. }) = cmd.end(Reason::End) else { panic!() };
        same(&[(s(c.start), s(c.end))], &[(0.7, 2.45)]);
        // too soon for the detector, but the command before it had ended
        let (mut cmd, _) = hear(1.0, Params::default(), &[(1000, 0.8), (0, 0.5)]);
        assert!(cmd.trigger_too_soon(cmd.pos).unwrap().is_empty());
        let events = cmd.feed(&audio(&[(0, 0.5), (1000, 1.0), (0, 1.0)])).unwrap();
        assert!(matches!(events.last(), Some(Event::Command { cut: Some(_), .. })));
        // with nothing said there is nothing to keep
        let (mut cmd, _) = hear(0.0, Params::default(), &[(0, 1.0)]);
        assert!(cmd.trigger_too_soon(cmd.pos).unwrap().is_empty());
        assert!(matches!(hear_next(&mut cmd, &[(0, 1.0)])[..], [Event::Command { reason: Reason::NewTrigger, cut: None, .. }]));
    }

    #[test]
    fn speech_that_is_going_on_needs_less_to_stay() {
        /// The level is the probability, in thousandths.
        struct Level;
        impl Probability for Level {
            fn prob(&mut self, block: &[i16]) -> Result<f32, String> {
                Ok(block[0] as f32 / 1000.0)
            }
        }
        let end = |sounds: &[(i16, f32)]| {
            let events = hear_next(&mut Comando::new(Level, Turn(1.0), Params::default()), sounds);
            let Some(Event::Command { reason, cut, .. }) = events.last() else { panic!("{sounds:?}") };
            (*reason, cut.as_ref().map(|c| s(c.end)))
        };
        assert_eq!(end(&[(400, 5.0)]), (Reason::NoSpeech, None));
        let (reason, Some(at)) = end(&[(900, 1.0), (400, 3.0), (200, 1.0)]) else { panic!() };
        assert_eq!(reason, Reason::Turn);
        same(&[(0.0, at)], &[(0.0, 4.1)]);
    }

    #[test]
    fn a_value_that_makes_no_sense_is_refused() {
        let refused = |change: fn(&mut Params)| {
            let mut p = Params::default();
            change(&mut p);
            p.check().err()
        };
        assert_eq!(refused(|_| ()), None);
        assert_eq!(refused(|p| (p.turn_threshold, p.story_after_s, p.far_s) = (1.1, 1e9, 0.0)), None);
        assert_eq!(refused(|p| p.far_s = f32::INFINITY).unwrap(), "--far-s inf: it goes from 0 to 3600");
        assert_eq!(refused(|p| p.wait_s = -1.0).unwrap(), "--wait-s -1: it goes from 0 up");
        assert!(refused(|p| p.piece_max_s = 0.0).is_some() && refused(|p| p.max_s = f32::NAN).is_some());
        assert!(refused(|p| p.threshold = 0.0).is_some() && refused(|p| p.threshold = 1.5).is_some());
    }

    #[test]
    fn a_command_that_starts_as_the_wait_ends_is_heard() {
        let (_, events) = hear(0.0, Params::default(), &[(0, 3.95), (1000, 1.0), (0, 3.0)]);
        let Some(Event::Command { cut: Some(c), .. }) = events.last() else { panic!() };
        same(&[(s(c.start), s(c.end))], &[(3.65, 5.05)]);
        // a click there is not one
        let (_, events) = hear(0.0, Params::default(), &[(0, 3.95), (1000, 0.03), (0, 0.2)]);
        assert!(matches!(events[..], [Event::Command { reason: Reason::NoSpeech, cut: None, .. }]));
    }

    #[test]
    fn a_word_right_after_the_wake_word_is_a_command() {
        // "ei luna" goes on for this long after the trigger (or ends before it), and then what comes next
        let after = |luna: f32, next: &[(i16, f32)]| {
            let mut cmd = Comando::new(Loud, Turn(0.0), Params::default());
            for block in audio(&[(0, 1.0), (1000, 1.0 + luna.min(0.0)), (0, -luna.min(0.0))]).chunks(320) {
                cmd.feed(block).unwrap();
            }
            let from = cmd.pos;
            let events = hear_next(&mut cmd, &[&[(1000, luna.max(0.0))], next].concat());
            let Some(Event::Command { reason, cut, .. }) = events.last() else { panic!("{luna} {next:?}") };
            (*reason, cut.as_ref().map(|c| (s(c.start - from), s(c.end - from))))
        };
        let quiet = (0, 5.0);
        for luna in [-0.02, 0.0, 0.01, 0.15] {
            assert_eq!(after(luna, &[quiet]), (Reason::NoSpeech, None)); // only the end of "luna"
        }
        let more = vec![(0, 0.5), (1000, 1.0), quiet];
        for (luna, next, end) in [(0.24, vec![quiet], 0.34), (0.24, more, 1.84), (0.5, vec![quiet], 0.6)] {
            let (reason, Some(cut)) = after(luna, &next) else { panic!("{luna} {next:?}") };
            assert_eq!(reason, Reason::Silence);
            same(&[cut], &[(0.0, end)]);
        }
        // with nothing to keep aside, Smart Turn is asked at the first pause, as in any command
        let mut cmd = Comando::new(Loud, Turn(1.0), Params { min_command_ms: 0, ..Params::default() });
        cmd.feed(&audio(&[(0, 1.0), (1000, 1.0)])).unwrap();
        let from = cmd.pos;
        let events = hear_next(&mut cmd, &[(1000, 0.24), quiet]);
        let [Event::SpeechStart { .. }, Event::Command { reason: Reason::Turn, cut: Some(c), .. }] = &events[..] else { panic!() };
        same(&[(s(c.start - from), s(c.end - from)), (0.0, s(c.decision - from))], &[(0.0, 0.34), (0.0, 0.5)]);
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
        same(&talk(&[(1000, 25.2), (0, 4.0)]), &[(0.0, 15.0), (15.0, 25.3)]);
        let one = Params { piece_s: 40.0, ..Params::default() };
        same(&pieces(one, &[(1000, 26.0), (0, 4.0)]), &[(0.0, 25.0), (25.0, 26.1)]);
    }

    #[test]
    fn a_piece_waits_at_most_5_s_more() {
        let clicks = [&[(1000, 24.5)], &[(0, 0.8), (1000, 0.1)].repeat(8)[..], &[(0, 4.0)]].concat();
        same(&pieces(Params::default(), &clicks), &[(0.0, 29.4), (29.4, 31.8)]);
        // even in a silence that outlasts a whole piece
        let patient = Params { story_silence_ms: 60_000, far_db: 0.0, max_s: 58.0, ..Params::default() };
        let found = pieces(patient, &[(1000, 24.5), (0, 31.0), (1000, 9.0)]);
        same(&found, &[(0.0, 24.5), (24.5, 39.5), (39.5, 47.5), (47.5, 58.0)]);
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
        for round in 0..80 {
            let other = [1000, TV][round % 2]; // in half of them the TV speaks too
            let mut sounds = vec![(1000, 12.0)];
            for _ in 0..30 {
                sounds.push((0, [0.05, 0.1, 0.2, 0.3, 0.6, 1.2, 2.5][random(7)]));
                sounds.push(([1000, other][random(2)], [0.05, 0.1, 0.3, 0.5, 1.0, 4.0, 11.0][random(7)]));
            }
            let end = sounds.iter().map(|x| x.1).sum::<f32>() + 0.1;
            sounds.push((0, 4.0));
            let (found, heard) = (pieces(Params::default(), &sounds), audio(&sounds));
            if other != TV {
                same(&[(found[0].0, found[found.len() - 1].1)], &[(0.0, end)]);
            }
            for (a, b) in found {
                let piece = &heard[(a * RATE as f32) as usize..(b * RATE as f32) as usize];
                assert!(b - a < 35.04 && piece.iter().any(|&x| x >= 1000), "{a} {b} {sounds:?}");
                late += u32::from(b - a > 25.0);
            }
        }
        assert!(late > 0); // some did wait for a silence to end
    }

    /// People on TV beside a command at 1000: speech to the VAD, 13 dB weaker.
    const TV: i16 = 220;

    #[test]
    fn the_tv_does_not_hold_the_command() {
        let end = |p: Params, sounds: &[(i16, f32)]| {
            hear(0.0, p, sounds).1.into_iter().find_map(|e| match e {
                Event::Command { reason, cut: Some(c), .. } => Some((reason, s(c.end), s(c.decision))),
                _ => None,
            })
        };
        #[track_caller]
        fn ended(found: Option<(Reason, f32, f32)>, reason: Reason, end: f32, decision: f32) {
            let (r, e, d) = found.expect("it never ended");
            assert_eq!(r, reason);
            same(&[(e, d)], &[(end, decision)]);
        }
        let on = Params::default;
        let talk = [(1000, 3.0), (TV, 60.0)];
        ended(end(on(), &talk), Reason::Background, 5.1, 8.0); // 2 s after its last voice, plus pad_ms
        ended(end(on(), &[(1000, 3.0), (0, 1.0), (TV, 60.0)]), Reason::Background, 5.1, 8.0);
        assert!(end(Params { far_db: 0.0, ..on() }, &talk).is_none());
        assert!(end(Params { far_s: 0.0, ..on() }, &talk).is_none());
        ended(end(Params { far_db: 20.0, ..on() }, &[(1000, 3.0), (TV, 20.0), (0, 4.0)]), Reason::Silence, 23.1, 26.0);
        // a voice that drops a little is still the command's
        ended(end(on(), &[(1000, 3.0), (270, 20.0), (0, 4.0)]), Reason::Silence, 23.1, 26.0);
        // it is as loud as it gets in its first 3 s, and a shout after them does not change that
        ended(end(on(), &[(0, 2.0), (TV, 2.5), (1000, 5.0), (TV, 60.0)]), Reason::Background, 11.6, 14.5);
        ended(end(on(), &[(1000, 3.2), (20_000, 0.5), (1000, 10.0), (0, 4.0)]), Reason::Silence, 13.8, 16.7);
        // nor does a bang, which is not a voice
        ended(end(on(), &[(1000, 1.0), (BANG, 0.1), (1000, 10.0), (0, 4.0)]), Reason::Silence, 11.2, 14.1);
        ended(end(on(), &[&[(1000, 3.0)], &[(TV, 2.0), (BANG, 0.1)].repeat(20)[..]].concat()), Reason::Background, 5.1, 8.0);
        // a command with less than min_command_ms ends too: waiting would only bring more of the TV
        let long = Params { min_command_ms: 3000, ..on() };
        ended(end(long, &[(1000, 0.3), (TV, 60.0)]), Reason::Background, 2.42, 5.34);
    }

    #[test]
    fn each_command_has_its_own_voice() {
        // a short one is kept aside, and what joins it is the TV
        let (_, events) = hear(1.0, Params::default(), &[(1000, 0.3), (0, 1.0), (TV, 30.0)]);
        assert!(matches!(events[1], Event::Dropped { .. }));
        let Some(Event::Command { reason: Reason::Background, cut: Some(c), .. }) = events.last() else { panic!() };
        same(&[(s(c.start), s(c.end)), (0.0, s(c.decision))], &[(0.0, 2.42), (0.0, 5.34)]);
        // a new command starts over: the shout before it says nothing about the voice after it
        let (mut cmd, _) = hear(0.0, Params::default(), &[(20_000, 2.0), (0, 4.0)]);
        let events = hear_next(&mut cmd, &[(0, 0.5), (1000, 10.0), (0, 4.0)]);
        assert!(matches!(events.last(), Some(Event::Command { reason: Reason::Silence, cut: Some(_), .. })));
    }

    #[test]
    fn each_command_has_its_own_pauses() {
        // the first one ends with a pause where it could have been cut
        let (mut cmd, _) = hear(0.0, Params::default(), &[(1000, 16.0), (0, 0.5), (1000, 0.1), (0, 4.0)]);
        let (from, mut found) = (cmd.pos, Vec::new());
        for e in hear_next(&mut cmd, &[(0, 0.5), (1000, 26.0), (0, 4.0)]) {
            if let Event::Partial { cut, .. } | Event::Command { cut: Some(cut), .. } = e {
                found.push((s(cut.start - from), s(cut.end - from)));
            }
        }
        same(&found, &[(0.2, 15.2), (15.2, 26.6)]);
    }

    #[test]
    fn the_tv_is_never_a_piece() {
        let talk = |sounds: &[(i16, f32)]| pieces(Params::default(), sounds);
        same(&talk(&[(1000, 16.0), (0, 0.5), (TV, 30.0)]), &[(0.0, 18.1)]);
        same(&talk(&[(1000, 24.9), (0, 0.5), (TV, 30.0)]), &[(0.0, 27.0)]);
        // with no pause at all, the voice has to be there in the last second
        same(&talk(&[(1000, 24.5), (TV, 30.0)]), &[(0.0, 15.0), (15.0, 26.6)]);
        same(&talk(&[(1000, 22.5), (TV, 30.0)]), &[(0.0, 24.6)]);
        // the voice is back in time: the piece ends in the pause it made
        same(&talk(&[(1000, 16.0), (0, 0.5), (TV, 3.0), (1000, 3.0), (0, 4.0)]), &[(0.0, 16.25), (16.25, 22.6)]);
        // the audio of the piece is all there, however long the TV may speak
        let patient = Params { far_s: 20.0, ..Params::default() };
        let found = pieces(patient, &[(1000, 24.9), (0, 0.5), (TV, 18.0), (1000, 3.0), (0, 4.0)]);
        same(&found, &[(0.0, 25.15), (25.15, 46.5)]);
    }
}
