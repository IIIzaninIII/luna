//! Opens the models that the options ask for.

use std::path::{Path, PathBuf};

use luna_common::files::near;
use luna_common::onnx::open_session;
use luna_vad as turno;
use ort::environment::Environment;

use crate::detector::{Cascade, Detector, Gate, Livekit, RATE, Trigger};
use crate::options::Options;

/// Minimum interval between detections.
const INTERVAL: u64 = 2 * RATE as u64;
/// --cascata: the VAD's "suspicion", the audio replayed to the wake-word model when it wakes, and how
/// long it stays awake after the last speech (vad_bench T5: 1 s of pre-roll, 300 ms of hold).
const CASCADE_VAD_THRESHOLD: f32 = 0.5;
const CASCADE_HISTORY: usize = RATE;
const CASCADE_HOLD: usize = 3 * RATE / 10;

/// The folder of a speech model: as given, or its name in models/, next to the exe or in this repository.
pub fn stt_folder(model: &Path) -> PathBuf {
    let named = || near(&format!("models/{}", model.to_string_lossy()));
    Some(model.to_path_buf()).filter(|m| m.is_dir()).or_else(named).unwrap_or(model.to_path_buf())
}

/// The list of names for --texto: --names, or a nomes.txt if there is one.
pub fn read_names(o: &Options) -> Result<Vec<String>, String> {
    let Some(file) = o.names.clone().or_else(|| near("nomes.txt")) else { return Ok(Vec::new()) };
    luna_stt::names::read_file(&file)
}

fn open_detector(env: &Environment, model: &Path) -> Result<Livekit, String> {
    Livekit::open(open_session(env, model)?, model)
}

fn open_vad(env: &Environment, o: &Options) -> Result<turno::SileroVad, String> {
    turno::SileroVad::open(open_session(env, &o.vad_model)?)
}

/// The standard model alone or, with --micro, the micro → standard cascade (phase F), or, with
/// --cascata, the VAD → standard cascade. `env`: only one per process (ORT refuses a second one).
pub fn new_detector(o: &Options, env: &Environment) -> Result<Cascade, String> {
    let standard = Cascade::standard_only(Box::new(open_detector(env, &o.model)?));
    Ok(match &o.micro {
        Some(m) => standard.with_light(Box::new(open_detector(env, m)?), o.suspect),
        None if o.cascata => standard.with_light_window(
            Box::new(VadLight(turno::VadLight::new(open_vad(env, o)?))),
            CASCADE_VAD_THRESHOLD,
            CASCADE_HISTORY,
            CASCADE_HOLD,
        ),
        None => standard,
    })
}

pub fn new_trigger(o: &Options, env: &Environment, strict: bool) -> Result<Trigger, String> {
    Ok(Trigger::new(Box::new(new_detector(o, env)?), Gate::new(o.threshold, INTERVAL, strict)))
}

/// Silero as the light detector of --cascata.
struct VadLight(turno::VadLight);

impl Detector for VadLight {
    fn feed(&mut self, audio: &[f32]) -> Result<f32, String> {
        self.0.feed(audio)
    }

    fn reset(&mut self) {
        self.0.reset()
    }
}

pub fn new_comando(o: &Options, env: &Environment) -> Result<Option<turno::Comando>, String> {
    if !o.comando {
        return Ok(None);
    }
    let vad = open_vad(env, o)?;
    let turn = turno::SmartTurn::open(open_session(env, &o.turn_model)?)?;
    Ok(Some(turno::Comando::new(vad, turn, o.params.clone())))
}
