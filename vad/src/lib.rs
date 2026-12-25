//! luna-vad — what happens after the wake word: voice activity (Silero VAD) and end of turn (Smart Turn
//! v3.2) cut the spoken command out of a 16 kHz int16 stream. Born as a module of the `luna_engine`
//! wake-word runtime and as the Python prototype `ouvido/` (maquina.py, modelos.py), its parity reference.
//!
//! - [`SileroVad`]: Silero VAD v6.3 (MIT), 512-sample blocks + 64 samples of context; an all-zero
//!   block (the A50 headset's noise gate) counts as probability 0, and past the first 0.5 s of them
//!   the model does not run.
//! - [`WhisperMel`]: the log-mel features of `WhisperFeatureExtractor(chunk_length=8)` with
//!   `do_normalize=True` (zero mean, unit variance over the 8 s window).
//! - [`SmartTurn`]: Smart Turn v3.2 CPU (BSD-2): P(turn finished) from the last 8 s.
//! - [`Cutter`]: the state machine LISTENING → TRIGGERED → RECORDING → command.
//! - [`VadLight`]: Silero as an always-on light detector (e.g. in front of a wake-word model).
//! - [`lines`]: the events as JSON lines, with the WAVs they name.
//! - [`wav`] and [`resample`]: a minimal mono int16 WAV reader/writer and a streaming resampler to 16 kHz.

mod command;
pub mod lines;
pub mod resample;
mod silero;
mod smart_turn;
pub mod wav;

pub use command::{Called, Cut, Cutter, Event, Params, Reason};
pub use silero::{SileroVad, VAD_HOP, VadLight};
pub use smart_turn::{N_FRAMES, SmartTurn, TURN_WINDOW, WhisperMel};

/// The sample rate everything runs at.
pub const RATE: usize = 16_000;

fn err<E: std::fmt::Display>(context: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{context}: {e}")
}

/// What [`Cutter`] asks of its two models: Silero VAD and Smart Turn, or stand-ins in the tests.
pub trait Probability {
    fn prob(&mut self, audio: &[i16]) -> Result<f32, String>;

    /// Forgets the audio before this moment.
    fn reset(&mut self) {}
}
