//! luna_engine — Luna's ear, 24/7: the "ei luna" wake word (livekit-wakeword streaming model), the command after
//! it (--comando) and what it says (--texto).
//!
//! Modes:
//!   luna_engine --version
//!   luna_engine --list
//!   luna_engine --mic [N | name]       live; prints the detections (e.g. --mic "A50 Mic")
//!   luna_engine --wav file.wav         offline; detections and max score (--json writes the scores)
//!   luna_engine --protocol             raw int16 on stdin, JSON lines on stdout
//!                                      (the protocol of the comparison harness's Python workers)
//! Options: --model X.onnx  --threshold 0.45  --ort onnxruntime.dll  --json out.json  --record a.wav
//!          --no-eco (no EcoQoS, no memory trimming, the priority it was started with)  --verbose
//!          --mine DIR [--collect 0.3]  (phase C: saves audio and score of every near trigger; see mining.rs)
//!          --micro X_micro_audio.onnx [--suspect 0.1]  (phase F: always-on micro → standard cascade)
//!          --comando  (after "ei luna", Silero VAD + Smart Turn cut the spoken command: ../vad)
//!          --texto  (--comando, and what was said in each command: ../stt)
//!          --cascata  (Silero always on; the wake-word model only runs while there is speech)

/// `eprintln!`, except that it does not end the program if nobody reads stderr anymore.
macro_rules! note {
    ($($text:tt)*) => {{
        let _ = std::io::Write::write_all(&mut std::io::stderr(), format!("{}\n", format_args!($($text)*)).as_bytes());
    }};
}

mod capture;
mod detector;
mod mining;
mod process;
mod text;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use ort::session::Session;

use detector::{Cascade, Detector, FRAME, Gate, Livekit, RATE, Trigger};
/// Silero VAD + Smart Turn and the command state machine live in ../vad.
use luna_vad::json::text as json_text;
use luna_vad::{self as turno, resample, wav};

/// Model and threshold in use since 2026-12-19 (evening): r2 at 0.45, trained with real recordings
/// and loud TV (see wakeword/train/ei_luna_r2/RESULTS.md).
/// Before: r1 at 0.4 and 0.45; ei_luna_v2_tts at 0.7; and before that the v1 model at 0.5.
const DEFAULT_MODEL: &str = "models/ei_luna_r2.onnx";
const DEFAULT_THRESHOLD: f32 = 0.45;
/// Minimum interval between detections.
const INTERVAL: u64 = 2 * RATE as u64;
/// Thresholds at which --wav mode lists detections in the JSON.
const THRESHOLDS: [f64; 10] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];
/// Voice activity (MIT) and end of turn (BSD-2) for --comando and --cascata, from vad/ (see part_file).
const DEFAULT_VAD_MODEL: &str = "models/silero_vad_16k_op15.onnx";
const DEFAULT_TURN_MODEL: &str = "models/smart-turn-v3.2-cpu.onnx";
/// Speech to text (Apache-2.0) for --texto (see stt_folder).
const DEFAULT_STT_MODEL: &str = "cohere-2b-int8";
/// --cascata: the VAD's "suspicion", the audio replayed to the wake-word model when it wakes, and how
/// long it stays awake after the last speech (vad_bench T5: 1 s of pre-roll, 300 ms of hold).
const CASCADE_VAD_THRESHOLD: f32 = 0.5;
const CASCADE_HISTORY: usize = RATE;
const CASCADE_HOLD: usize = 3 * RATE / 10;

enum Mode {
    List,
    Mic(Option<capture::Selector>),
    Wav(PathBuf),
    Protocol,
}

struct Options {
    mode: Mode,
    model: PathBuf,
    ort: Option<PathBuf>,
    threshold: f32,
    json: Option<PathBuf>,
    record: Option<PathBuf>,
    eco: bool,
    verbose: bool,
    mine: Option<PathBuf>,
    collect: f32,
    micro: Option<PathBuf>,
    suspect: f32,
    comando: bool,
    cascata: bool,
    no_trigger: bool,
    vad_model: PathBuf,
    turn_model: PathBuf,
    texto: bool,
    stt_model: PathBuf,
    names: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    keep: usize,
    params: turno::Params,
    tail_s: f32,
    trim_end_ms: u32,
}

const HELP: &str = "\
usage: luna_engine (--list | --mic [N | part of the name] | --wav FILE.wav | --protocol) [options]
An option that does nothing with the others given only gets a warning, but --record, --mine and --json, which should
leave a file, are then an error (not in --protocol). So are two of --list, --mic and --wav, and --out with --no-wav.
  --model X.onnx    livekit-wakeword streaming model (default: models/ei_luna_r2.onnx, next to the
                    exe, or in wakeword/ in this repository)
  --threshold T     trigger threshold (default 0.45); minimum interval of 2 s between triggers
  --ort DLL         onnxruntime.dll (default: ORT_DYLIB_PATH, the exe folder, then this repository)
  --json OUT        (--wav) writes a summary and the per-frame scores
  --record FILE.wav (--mic) records the 16 kHz audio the model hears (to analyze later with --wav); a file
                    that is already there is an error, and after some 35 h it goes on in FILE_2.wav
  --no-eco          no EcoQoS and no memory trimming; keeps the priority it was started with
  --verbose         (--mic) prints the max score every 10 s
  --mine DIR        (--mic, --wav) saves 3 s before + 1 s after every score >= --collect
                    in DIR\\*.wav and DIR\\events.jsonl (phase C, false-alarm mining)
  --collect T       minimum score to save while mining (default 0.3)
  --micro X.onnx    cascade (phase F): the micro model (export_micro_audio.py) is always on and only
                    wakes the standard model when it goes above --suspect (default 0.1)
  --comando         after each detection, Silero VAD + Smart Turn v3.2 cut the spoken command out:
                    JSON lines {\"fala_inicio\"...} and {\"comando\": true, \"motivo\": ..., \"wav\": ...}
                    (--protocol, --mic, --wav); with --mic, only one at a time
    --out DIR       folder for the command WAVs (default: comandos); --no-wav writes none
    --keep N        keeps the N newest commands in --out (default 50), up to 500 MB; other WAVs there are not touched
    --turn-threshold P   Smart Turn probability that ends the command (default 0.95)
    --pause-ms MS        silence that asks Smart Turn (default 250)
    --reask-ms A,B       further asks in the same pause (default 500; \"none\" for none)
    --long-silence-ms MS ends without Smart Turn after this silence (default 2000)
    --story-after-s S    past this much speech (a story), the pauses below end it instead (default 6)
    --story-pause-ms MS  first Smart Turn ask in a story (default 1000)
    --story-reask-ms A,B further asks in a story (default 1500; \"none\" for none)
    --story-silence-ms MS ends a story without Smart Turn after this silence (default 3000)
    --min-speech-ms MS   speech that opens the command (default 100)
    --min-command-ms MS  a command with less speech than this waits: more speech joins it, else it is
                         delivered after --long-silence-ms (default 450; 0 turns it off). A piece of a long
                         speech also waits for this much speech after it
    --pre-pad-ms MS      margin kept before the speech in the WAV (default 300)
    --turn-pre-ms MS     audio before the speech that Smart Turn sees (default 100)
    --wait-s S           no speech this long after the trigger: gives up (default 4)
    --max-s S            longest command (default 0: no limit)
    --piece-s S          long speech comes in pieces: from S into a piece, the next pause of --pause-ms cuts it,
                         if speech goes on after it (default 15)
    --piece-max-s S      with no pause, cuts at the quietest moment by S; in a silence, up to 5 s later (default 25)
    --far-db DB          voices this much weaker than the command's own (its loudest in the first 3 s) are only
                         background, like a TV: they do not keep it open (default 12; 0 turns this off)
    --far-s S            nothing but background, or silence, for this long ends the command (default 5; 0 turns this off)
    --vad-threshold P    speech threshold (default 0.5; leaves speech below P - 0.15)
    --vad-model X / --turn-model X   (default models/silero_vad_16k_op15.onnx,
                    models/smart-turn-v3.2-cpu.onnx)
    --no-trigger    (--wav) starts already triggered, for recordings with no \"ei luna\"
    --tail-s S      (--wav) silence added after the file (default 3)
    --trim-end-ms MS (--wav) drops the end of the file (e.g. the click of the key that stopped it)
  --texto           --comando, and after each piece a JSON line with what was said, from Cohere Transcribe 2
                    on the CPU: {\"transcricao\": true, \"final\": .., \"texto\": .., \"confianca\": ..}
                    (\"duvidoso\": probably noise, or a text that the model, in a loop, never finished; in the last
                    line of a long speech, \"texto_completo\" has all its pieces and \"partes_com_erro\" how many
                    are missing or were cut in a loop)
    --stt-model M        folder of the model, or its name in models\\ (default cohere-2b-int8; cohere-nano-int8 is lighter)
    --names FILE         names the text may have, one per line, in UTF-8 (default: nomes.txt next to the exe or in
                         this repository, if there is one)
  --cascata         Silero VAD always on in front of the wake-word model, which only runs while there is
                    speech (1 s replayed on waking); cannot be used with --micro
  --version         prints the version";

/// Where the option works, if it does nothing with the others given.
fn needs(o: &Options, option: &str) -> Option<&'static str> {
    let (mic, wav) = (matches!(o.mode, Mode::Mic(_)), matches!(o.mode, Mode::Wav(_)));
    let only = match option {
        "--record" | "--verbose" if !mic => "with --mic",
        "--no-eco" if !mic && !matches!(o.mode, Mode::Protocol) => "with --mic or --protocol",
        "--json" if !wav || o.comando => "with --wav, without --comando",
        "--mine" | "--collect" if !mic && (!wav || o.comando) => "with --mic, or with --wav without --comando",
        "--collect" if o.mine.is_none() => "with --mine",
        "--suspect" if o.micro.is_none() => "with --micro",
        "--model" | "--threshold" | "--micro" | "--cascata" if o.no_trigger => "without --no-trigger",
        "--stt-model" | "--names" if !o.texto => "with --texto",
        "--vad-model" if !o.comando && !o.cascata => "with --comando or --cascata",
        "--out" | "--no-wav" | "--keep" | "--turn-threshold" | "--pause-ms" | "--reask-ms" | "--long-silence-ms"
        | "--story-after-s" | "--story-pause-ms" | "--story-reask-ms" | "--story-silence-ms" | "--min-speech-ms"
        | "--min-command-ms" | "--pre-pad-ms" | "--turn-pre-ms" | "--wait-s" | "--max-s" | "--piece-s"
        | "--piece-max-s" | "--far-db" | "--far-s" | "--vad-threshold" | "--turn-model"
            if !o.comando =>
        {
            "with --comando"
        }
        "--keep" if o.out_dir.is_none() => "without --no-wav",
        "--tail-s" | "--trim-end-ms" if !wav || !o.comando => "with --wav --comando",
        _ => return None,
    };
    Some(only)
}

/// Warns of the options that do nothing. One that should leave a file is an error, except in --protocol: the program on
/// the other side may have always sent it.
fn check_options(o: &Options, given: &[String]) -> Result<(), String> {
    let has = |op: &&str| given.iter().any(|g| g == op);
    if !has(&"--protocol") {
        if given.iter().filter(|g| ["--list", "--mic", "--wav"].contains(&g.as_str())).count() > 1 {
            return Err("only one of --list, --mic and --wav at a time, and only once".into());
        }
        if has(&"--out") && has(&"--no-wav") {
            return Err("--out does nothing with --no-wav: use one".into());
        }
    }
    for op in given {
        let Some(only) = needs(o, op) else { continue };
        let text = format!("{op} only works {only}");
        if ["--record", "--mine", "--json"].contains(&op.as_str()) && !matches!(o.mode, Mode::Protocol) {
            return Err(text);
        }
        note!("warning: {text}; ignored");
    }
    Ok(())
}

fn read_options(args: Vec<String>) -> Result<Options, String> {
    let mut a = args.into_iter().peekable();
    let mut given = Vec::new();
    let mut mode = None;
    let mut o = Options {
        mode: Mode::List,
        model: part_file("wakeword", DEFAULT_MODEL),
        ort: None,
        threshold: DEFAULT_THRESHOLD,
        json: None,
        record: None,
        eco: true,
        verbose: false,
        mine: None,
        collect: 0.3,
        micro: None,
        suspect: 0.1,
        comando: false,
        cascata: false,
        no_trigger: false,
        vad_model: part_file("vad", DEFAULT_VAD_MODEL),
        turn_model: part_file("vad", DEFAULT_TURN_MODEL),
        texto: false,
        stt_model: DEFAULT_STT_MODEL.into(),
        names: None,
        out_dir: Some(PathBuf::from("comandos")),
        keep: 50,
        params: turno::Params::default(),
        tail_s: 3.0,
        trim_end_ms: 0,
    };
    let value = |a: &mut std::iter::Peekable<std::vec::IntoIter<String>>, op: &str| {
        a.next().ok_or_else(|| format!("{op} needs a value"))
    };
    let number = |s: String, op: &str| {
        let n = s.parse::<f32>().ok().filter(|n| n.is_finite() && *n >= 0.0);
        n.ok_or_else(|| format!("{op} must be a number, 0 or more"))
    };
    let keep = |s: String| {
        let n = s.parse().ok().filter(|&n| n > 0);
        n.ok_or("--keep must be a whole number, 1 or more (--no-wav keeps none)")
    };
    while let Some(arg) = a.next() {
        given.push(arg.clone());
        match arg.as_str() {
            "--list" => mode = Some(Mode::List),
            "--mic" => {
                let sel = match a.peek() {
                    Some(s) if !s.starts_with("--") => {
                        let s = a.next().unwrap();
                        Some(match s.parse() {
                            Ok(n) => capture::Selector::Index(n),
                            Err(_) => capture::Selector::Name(s),
                        })
                    }
                    _ => None,
                };
                mode = Some(Mode::Mic(sel));
            }
            "--wav" => mode = Some(Mode::Wav(value(&mut a, "--wav")?.into())),
            "--protocol" => mode = Some(Mode::Protocol),
            "--model" => o.model = value(&mut a, "--model")?.into(),
            "--ort" => o.ort = Some(value(&mut a, "--ort")?.into()),
            "--threshold" => o.threshold = number(value(&mut a, "--threshold")?, "--threshold")?,
            "--json" => o.json = Some(value(&mut a, "--json")?.into()),
            "--record" => o.record = Some(value(&mut a, "--record")?.into()),
            "--micro" => o.micro = Some(value(&mut a, "--micro")?.into()),
            "--suspect" => o.suspect = number(value(&mut a, "--suspect")?, "--suspect")?,
            "--mine" => o.mine = Some(value(&mut a, "--mine")?.into()),
            "--collect" => o.collect = number(value(&mut a, "--collect")?, "--collect")?,
            "--no-eco" => o.eco = false,
            "--comando" => o.comando = true,
            "--texto" => (o.comando, o.texto) = (true, true),
            "--stt-model" => o.stt_model = value(&mut a, "--stt-model")?.into(),
            "--names" => o.names = Some(value(&mut a, "--names")?.into()),
            "--cascata" => o.cascata = true,
            "--no-trigger" => o.no_trigger = true,
            "--vad-model" => o.vad_model = value(&mut a, "--vad-model")?.into(),
            "--turn-model" => o.turn_model = value(&mut a, "--turn-model")?.into(),
            "--out" => o.out_dir = Some(value(&mut a, "--out")?.into()),
            "--no-wav" => o.out_dir = None,
            "--keep" => o.keep = keep(value(&mut a, "--keep")?)?,
            "--turn-threshold" => o.params.turn_threshold = number(value(&mut a, "--turn-threshold")?, "--turn-threshold")?,
            "--pause-ms" => o.params.pause_ms = number(value(&mut a, "--pause-ms")?, "--pause-ms")? as u32,
            "--reask-ms" => {
                let v = value(&mut a, "--reask-ms")?;
                o.params.reasks_ms = if v == "none" {
                    Vec::new()
                } else {
                    v.split(',').map(|x| number(x.trim().to_string(), "--reask-ms").map(|n| n as u32)).collect::<Result<_, _>>()?
                };
                o.params.reasks_ms.sort_unstable();
            }
            "--story-after-s" => o.params.story_after_s = number(value(&mut a, "--story-after-s")?, "--story-after-s")?,
            "--story-pause-ms" => {
                o.params.story_pause_ms = number(value(&mut a, "--story-pause-ms")?, "--story-pause-ms")? as u32
            }
            "--story-reask-ms" => {
                let v = value(&mut a, "--story-reask-ms")?;
                o.params.story_reasks_ms = if v == "none" {
                    Vec::new()
                } else {
                    v.split(',')
                        .map(|x| number(x.trim().to_string(), "--story-reask-ms").map(|n| n as u32))
                        .collect::<Result<_, _>>()?
                };
                o.params.story_reasks_ms.sort_unstable();
            }
            "--story-silence-ms" => {
                o.params.story_silence_ms = number(value(&mut a, "--story-silence-ms")?, "--story-silence-ms")? as u32
            }
            "--long-silence-ms" => {
                o.params.long_silence_ms = number(value(&mut a, "--long-silence-ms")?, "--long-silence-ms")? as u32
            }
            "--min-command-ms" => {
                o.params.min_command_ms = number(value(&mut a, "--min-command-ms")?, "--min-command-ms")? as u32
            }
            "--turn-pre-ms" => o.params.turn_pre_ms = number(value(&mut a, "--turn-pre-ms")?, "--turn-pre-ms")? as u32,
            "--pre-pad-ms" => o.params.pre_pad_ms = number(value(&mut a, "--pre-pad-ms")?, "--pre-pad-ms")? as u32,
            "--min-speech-ms" => {
                o.params.min_speech_ms = number(value(&mut a, "--min-speech-ms")?, "--min-speech-ms")? as u32
            }
            "--wait-s" => o.params.wait_s = number(value(&mut a, "--wait-s")?, "--wait-s")?,
            "--max-s" => o.params.max_s = number(value(&mut a, "--max-s")?, "--max-s")?,
            "--piece-s" => o.params.piece_s = number(value(&mut a, "--piece-s")?, "--piece-s")?,
            "--piece-max-s" => o.params.piece_max_s = number(value(&mut a, "--piece-max-s")?, "--piece-max-s")?,
            "--far-db" => o.params.far_db = number(value(&mut a, "--far-db")?, "--far-db")?,
            "--far-s" => o.params.far_s = number(value(&mut a, "--far-s")?, "--far-s")?,
            "--vad-threshold" => {
                o.params.threshold = number(value(&mut a, "--vad-threshold")?, "--vad-threshold")?;
                o.params.neg_threshold = (o.params.threshold - 0.15).max(0.01);
            }
            "--tail-s" => o.tail_s = number(value(&mut a, "--tail-s")?, "--tail-s")?.min(3600.0),
            "--trim-end-ms" => o.trim_end_ms = number(value(&mut a, "--trim-end-ms")?, "--trim-end-ms")? as u32,
            "--verbose" => o.verbose = true,
            "-h" | "--help" => {
                send(HELP)?;
                std::process::exit(0);
            }
            "--version" => {
                send(concat!("luna_engine ", env!("CARGO_PKG_VERSION")))?;
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{HELP}")),
        }
    }
    o.mode = mode.ok_or_else(|| HELP.to_string())?;
    o.params.check()?;
    if o.cascata && o.micro.is_some() {
        return Err("--cascata and --micro are two different cascades: use one".into());
    }
    if o.no_trigger && !(o.comando && matches!(o.mode, Mode::Wav(_))) {
        return Err("--no-trigger only works with --wav --comando".into());
    }
    check_options(&o, &given)?;
    Ok(o)
}

/// Folder of the executable.
fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))
}

/// Repository root when running from engine/target/<profile>/luna_engine.exe.
fn repo_dir() -> Option<PathBuf> {
    exe_dir().and_then(|d| d.ancestors().nth(3).map(Path::to_path_buf))
}

/// A file next to the exe or in the repository, if it exists.
fn near(rel: &str) -> Option<PathBuf> {
    [exe_dir(), repo_dir()].into_iter().flatten().map(|d| d.join(rel)).find(|p| p.exists())
}

fn default_file(rel: &str) -> PathBuf {
    near(rel).unwrap_or(rel.into())
}

/// A model that comes with a part of this repository: next to the exe (the release package) or in the part's folder.
fn part_file(part: &str, rel: &str) -> PathBuf {
    let p = default_file(rel);
    if p.exists() { p } else { default_file(&format!("{part}/{rel}")) }
}

/// The folder of a speech model: as given, or its name in models/, next to the exe or in this repository.
fn stt_folder(model: &Path) -> PathBuf {
    if model.is_dir() { model.to_path_buf() } else { default_file(&format!("models/{}", model.to_string_lossy())) }
}

/// The list of names for --texto: --names, or a nomes.txt if there is one.
fn read_names(o: &Options) -> Result<Vec<String>, String> {
    let Some(file) = o.names.clone().or_else(|| near("nomes.txt")) else { return Ok(Vec::new()) };
    luna_stt::names::read_file(&file)
}

/// Always the path of a file that exists: with a bare name Windows would look for it by itself, and find the old one
/// in System32.
fn ort_path(o: &Options) -> Result<PathBuf, String> {
    let given = o.ort.clone().or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from));
    let Some(p) = given else {
        let missing = "onnxruntime.dll is not next to luna_engine.exe nor in this repository: run install.ps1, or use --ort";
        return near("onnxruntime.dll").ok_or(missing.into());
    };
    // a relative path may start at the exe folder too, as in ort
    let found = exe_dir().map(|d| d.join(&p)).filter(|f| f.is_file()).or_else(|| std::path::absolute(&p).ok());
    let missing = || format!("ONNX Runtime not found: {} (from --ort or ORT_DYLIB_PATH)", p.display());
    found.filter(|f| f.is_file()).ok_or_else(missing)
}

/// ONNX Runtime with 1 thread and no busy spinning (same as the comparison harness's
/// economical ONNX settings).
fn ort_environment(o: &Options) -> Result<ort::environment::Environment, String> {
    let dll = ort_path(o)?;
    ort::init_from(&dll)
        .map_err(|e| format!("load {}: {e}", dll.display()))?
        .with_name("luna_engine")
        .with_telemetry(false) // on by default in the DLL for Windows
        .build()
        .map_err(|e| format!("create ORT environment: {e}"))
}

fn open_detector(env: &ort::environment::Environment, model: &Path) -> Result<Livekit, String> {
    Livekit::open(open_session(env, model)?, model)
}

/// A session with the economical settings: 1 thread, no spinning, no memory arena.
fn open_session(env: &ort::environment::Environment, model: &Path) -> Result<Session, String> {
    if !model.exists() {
        return Err(format!("model not found: {}", model.display()));
    }
    let f = |e: ort::Error<ort::session::builder::SessionBuilder>| format!("session options: {e}");
    let mut session = Session::builder(env)
        .map_err(|e| format!("create session: {e}"))?
        .with_intra_threads(1)
        .map_err(f)?
        .with_inter_threads(1)
        .map_err(f)?
        .with_intra_op_spinning(false)
        .map_err(f)?
        .with_inter_op_spinning(false)
        .map_err(f)?
        // same as livekit's session_options() (only affects arm64)
        .with_config_entry("mlas.disable_kleidiai", "1")
        .map_err(f)?
        // no memory arena: ~2 MB less private memory, same speed
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(f)?;
    session.commit_from_file(model).map_err(|e| format!("open {}: {e}", model.display()))
}

fn open_vad(env: &ort::environment::Environment, o: &Options) -> Result<turno::SileroVad, String> {
    turno::SileroVad::open(open_session(env, &o.vad_model)?)
}

/// The standard model alone or, with --micro, the micro → standard cascade (phase F), or, with
/// --cascata, the VAD → standard cascade. `env`: only one per process (ORT refuses a second one).
fn new_detector(o: &Options, env: &ort::environment::Environment) -> Result<Cascade, String> {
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

fn new_trigger(o: &Options, env: &ort::environment::Environment, strict: bool) -> Result<Trigger, String> {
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

fn new_comando(o: &Options, env: &ort::environment::Environment) -> Result<Option<turno::Comando>, String> {
    if !o.comando {
        return Ok(None);
    }
    let vad = open_vad(env, o)?;
    let turn = turno::SmartTurn::open(open_session(env, &o.turn_model)?)?;
    Ok(Some(turno::Comando::new(vad, turn, o.params.clone())))
}

/// One line on stdout, whole: the text thread writes there too.
fn send(line: &str) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}").and_then(|_| out.flush()).map_err(|e| format!("stdout: {e}"))
}

/// The JSON line of a detection.
fn detection(d: &detector::Detection) -> String {
    format!("{{\"det\": true, \"pos\": {}, \"nota\": {:?}}}", d.pos, round_to(d.score as f64, 2))
}

/// Turns --comando events into JSON lines and writes the command WAVs.
struct CommandOut {
    folder: Option<wav::Folder>,
    /// The last WAV could not be written, and stderr already says so.
    failing: bool,
    /// --wav: names the WAVs after the input file and the position (reproducible); otherwise the time
    stem: Option<String>,
    /// --texto
    text: Option<text::Writer>,
}

impl CommandOut {
    fn new(o: &Options, env: &ort::environment::Environment, stem: Option<String>) -> Result<Self, String> {
        let folder = o.out_dir.as_ref().map(|d| wav::Folder::open(d, o.keep)).transpose()?;
        let text = if o.texto {
            let options = luna_stt::Options { names: read_names(o)?, ..Default::default() };
            let eco = o.eco && stem.is_none(); // --wav never calls economize()
            let model = stt_folder(&o.stt_model);
            if !model.is_dir() {
                let name = o.stt_model.display();
                return Err(format!("speech model not found: {name} (install.ps1 -Model {name} downloads it)"));
            }
            Some(text::Writer::start(env, &model, options, eco)?)
        } else {
            None
        };
        Ok(CommandOut { folder, failing: false, stem, text })
    }

    /// The event's line, and then its audio to the text thread.
    fn emit(&mut self, ev: turno::Event) -> Result<(), String> {
        send(&self.line(&ev))?;
        if let Some(t) = &self.text {
            t.event(ev);
        }
        Ok(())
    }

    /// Waits for the texts still to come (--texto).
    fn finish(&self) {
        if let Some(t) = &self.text {
            t.wait();
        }
    }

    fn line(&mut self, ev: &turno::Event) -> String {
        let s = |pos: u64| round_to(pos as f64 / RATE as f64, 3);
        match *ev {
            turno::Event::SpeechStart { at } => format!("{{\"fala_inicio\": true, \"t\": {:?}}}", s(at)),
            turno::Event::Dropped { start, end } => {
                format!("{{\"curto_em_espera\": true, \"inicio_s\": {:?}, \"fim_s\": {:?}}}", s(start), s(end))
            }
            turno::Event::Joined { at } => format!("{{\"gatilho_no_comando\": true, \"t\": {:?}}}", s(at)),
            turno::Event::Command { reason, trigger, cut: None } => {
                format!("{{\"comando\": true, \"motivo\": \"{}\", \"gatilho_s\": {:?}}}", reason.name(), s(trigger))
            }
            turno::Event::Partial { trigger, cut: ref c } => {
                let wav = self.save(c);
                format!(
                    "{{\"parcial\": true, \"parte\": {}, \"inicio_s\": {:?}, \"fim_s\": {:?}, \"dur_s\": {:?}, \"gatilho_s\": {:?}, {wav}}}",
                    c.part,
                    s(c.start),
                    s(c.end),
                    round_to((c.end - c.start) as f64 / RATE as f64, 3),
                    s(trigger)
                )
            }
            turno::Event::Command { reason, trigger, cut: Some(ref c) } => {
                let wav = self.save(c);
                let st = c.smart_turn.map_or("null".to_string(), |p| format!("{:?}", round_to(p as f64, 3)));
                format!(
                    "{{\"comando\": true, \"parte\": {}, \"inicio_s\": {:?}, \"fim_s\": {:?}, \"dur_s\": {:?}, \"decisao_s\": {:?}, \"motivo\": \"{}\", \"smart_turn\": {st}, \"gatilho_s\": {:?}, {wav}}}",
                    c.part,
                    s(c.start),
                    s(c.end),
                    round_to((c.end - c.start) as f64 / RATE as f64, 3),
                    s(c.decision),
                    reason.name(),
                    s(trigger)
                )
            }
        }
    }

    /// Writes the piece's WAV (when there is an --out folder) and returns what the line says about it. A WAV that
    /// cannot be written must not stop the assistant: --texto does not even need it.
    fn save(&mut self, c: &turno::Cut) -> String {
        let Some(folder) = &mut self.folder else { return "\"wav\": null".into() };
        let name = match &self.stem {
            Some(st) => format!("{st}_{:07}ms", c.start * 1000 / RATE as u64),
            None => process::stamp(),
        };
        match folder.save(&name, c.part, &c.audio) {
            Ok(path) => {
                self.failing = false;
                format!("\"wav\": {}", json_text(&path.to_string_lossy()))
            }
            Err(e) => {
                if !self.failing {
                    note!("{} the command WAVs cannot be written: {e}", process::now());
                    self.failing = true;
                }
                format!("\"wav\": null, \"erro\": {}", json_text(&e))
            }
        }
    }
}

/// Rounds like Python's `round(x, n)` (for ordinary values).
fn round_to(x: f64, places: i32) -> f64 {
    let m = 10f64.powi(places);
    (x * m).round() / m
}

// ---------------------------------------------------------------- --wav

/// Detections: score >= threshold and >= 2 s since the last one.
fn detections(times: &[f64], scores: &[f32], threshold: f64) -> Vec<f64> {
    let (mut out, mut last) = (Vec::new(), -1e9f64);
    for (t, &n) in times.iter().zip(scores) {
        if n as f64 >= threshold && t - last >= 2.0 {
            out.push(round_to(*t, 2));
            last = *t;
        }
    }
    out
}

fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let (i, frac) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < s.len() { s[i] + (s[i + 1] - s[i]) * frac } else { s[i] }
}

fn wav_mode(o: &Options, file: &Path) -> Result<(), String> {
    let (mut audio, rate) = wav::read(file)?;
    if rate as usize != RATE {
        // same path as the microphone: float, resampler in 80 ms blocks, back to int16
        let mut r = resample::Resampler::new(rate);
        let x: Vec<f32> = audio.iter().map(|&s| s as f32 / 32768.0).collect();
        let mut y = Vec::with_capacity(audio.len() * RATE / rate as usize + FRAME);
        for block in x.chunks((rate as usize * 80 / 1000).max(1)) {
            r.process(block, &mut y);
        }
        audio = y.into_iter().map(resample::to_i16).collect();
        note!("(resampled from {rate} Hz to 16 kHz)");
    }
    let env = ort_environment(o)?;
    if o.comando {
        return wav_command_mode(o, &env, file, audio);
    }
    let mut det = new_detector(o, &env)?;
    let mut miner = match &o.mine {
        Some(p) => Some(mining::Miner::new(p, o.collect, o.threshold, &o.model)?),
        None => None,
    };
    let mut frame = vec![0f32; FRAME];
    let (mut scores, mut times) = (Vec::new(), Vec::new());
    let mut spent = Duration::ZERO;
    let mut i = 0;
    while i + FRAME <= audio.len() {
        for (d, &s) in frame.iter_mut().zip(&audio[i..i + FRAME]) {
            *d = s as f32 / 32768.0;
        }
        let t0 = Instant::now();
        let score = det.feed(&frame)?;
        scores.push(score);
        spent += t0.elapsed();
        if let Some(m) = miner.as_mut() {
            m.feed(&audio[i..i + FRAME], score)?;
        }
        times.push((i + FRAME) as f64 / RATE as f64);
        i += FRAME;
    }
    if scores.is_empty() {
        return Err("audio shorter than 80 ms".into());
    }
    if let Some(m) = miner.as_mut() {
        m.finish()?;
    }
    let dur = audio.len() as f64 / RATE as f64;
    let ms_per_s = round_to(1000.0 * spent.as_secs_f64() / dur, 2);
    let v: Vec<f64> = scores.iter().map(|&n| n as f64).collect();
    let (mut imax, mut max) = (0, f64::MIN);
    for (k, &x) in v.iter().enumerate() {
        if x > max {
            (imax, max) = (k, x);
        }
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let p99 = percentile(&v, 99.0);
    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let dets = detections(&times, &scores, o.threshold as f64);
    send(&format!(
        "luna_engine {name}: max={:.4} at {:.2} s; {} detection(s) @{}: {:?} ({ms_per_s} ms/s)",
        max, times[imax], dets.len(), o.threshold, dets
    ))?;
    if let Some((f, n)) = det.standard_usage() {
        send(&format!("  cascade: standard awake {:.1}% of the time, {n} wake(s)", 100.0 * f))?;
    }

    if let Some(out) = &o.json {
        let mut j = String::new();
        j.push_str(&format!(
            "{{\"engine\": \"luna_engine\", \"model\": {}, \"results\": [{{\"file\": {}, \"duration_s\": {:?}, \"ms_per_s\": {:?}, \"score\": {{\"max\": {:?}, \"mean\": {:?}, \"p99\": {:?}, \"t_max\": {:?}, \"detections\": {{",
            json_text(&o.model.to_string_lossy()),
            json_text(&name),
            round_to(dur, 1),
            ms_per_s,
            round_to(max, 4),
            round_to(mean, 4),
            round_to(p99, 4),
            round_to(times[imax], 2)
        ));
        let parts: Vec<String> = THRESHOLDS
            .iter()
            .map(|&l| format!("\"{l:?}\": {:?}", detections(&times, &scores, l)))
            .collect();
        j.push_str(&parts.join(", "));
        j.push_str("}}, \"scores\": [");
        let ns: Vec<String> = scores.iter().map(|n| format!("{n:?}")).collect();
        j.push_str(&ns.join(", "));
        j.push_str("]}]}\n");
        std::fs::write(out, j).map_err(|e| format!("write {}: {e}", out.display()))?;
    }
    Ok(())
}

/// --wav --comando: the same path as --protocol (20 ms blocks, strict 2 s interval), with JSON lines
/// on stdout and a summary at the end. LUNA_DUMP_VAD=file writes the VAD probabilities (float32).
fn wav_command_mode(o: &Options, env: &ort::environment::Environment, file: &Path, mut audio: Vec<i16>) -> Result<(), String> {
    const BLOCK: usize = 320;
    let trim = (o.trim_end_ms as usize * RATE / 1000).min(audio.len());
    audio.truncate(audio.len() - trim);
    audio.extend(std::iter::repeat_n(0i16, (o.tail_s.max(0.0) * RATE as f32) as usize));
    let mut trigger = if o.no_trigger { None } else { Some(new_trigger(o, env, true)?) };
    let mut cmd = new_comando(o, env)?.ok_or("--comando missing")?;
    let dump = std::env::var_os("LUNA_DUMP_VAD");
    if dump.is_some() {
        cmd.trace_vad();
    }
    let stem = file.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out = CommandOut::new(o, env, Some(stem))?;
    let (mut spent_wake, mut spent_cmd) = (Duration::ZERO, Duration::ZERO);
    if o.no_trigger {
        for ev in cmd.trigger(0, false)? {
            out.emit(ev)?;
        }
    }
    for block in audio.chunks_exact(BLOCK) {
        let t0 = Instant::now();
        let det = match trigger.as_mut() {
            Some(t) => t.process(block)?.1,
            None => None,
        };
        let t1 = Instant::now();
        spent_wake += t1 - t0;
        // the protocol's order: the events of this block, the detection, then what it started
        let evs = cmd.feed(block)?;
        let started = match &det {
            Some(d) => cmd.trigger(d.pos, d.repeated)?,
            None => match trigger.as_ref().and_then(|t| t.too_soon) {
                Some(pos) => cmd.trigger_too_soon(pos)?,
                None => Vec::new(),
            },
        };
        spent_cmd += t1.elapsed();
        for ev in evs {
            out.emit(ev)?;
        }
        if let Some(d) = det {
            send(&detection(&d))?;
        }
        for ev in started {
            out.emit(ev)?;
        }
        out.finish(); // offline the audio does not wait: the text goes right after its command
    }
    if let Some(ev) = cmd.end(turno::Reason::End) {
        out.emit(ev)?;
        out.finish();
    }
    let dur = audio.len() as f64 / RATE as f64;
    let (calls, skipped) = cmd.vad_counts();
    let asks = cmd.turn_asks.max(1);
    send(&format!(
        "{{\"resumo\": true, \"dur_s\": {:?}, \"ms_por_s_gatilho\": {:?}, \"ms_por_s_comando\": {:?}, \"vad_chamadas\": {calls}, \"vad_puladas\": {skipped}, \"consultas_turno\": {}, \"ms_por_consulta\": {:?}}}",
        round_to(dur, 2),
        round_to(1000.0 * spent_wake.as_secs_f64() / dur, 2),
        round_to(1000.0 * spent_cmd.as_secs_f64() / dur, 2),
        cmd.turn_asks,
        round_to(1000.0 * cmd.turn_spent.as_secs_f64() / asks as f64, 1)
    ))?;
    if let (Some(path), Some(trace)) = (dump, cmd.take_vad_trace()) {
        let bytes: Vec<u8> = trace.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes).map_err(|e| format!("LUNA_DUMP_VAD: {e}"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------- --protocol

/// Speaks the line protocol of the comparison harness's Python workers, whose JSON keys are
/// Portuguese and are kept as they are so the harness can read every engine the same way:
/// `{"pronto": true}` (ready), `{"det": true, "pos": .., "nota": ..}` (detection, score) and
/// `{"status": true, "ms_por_s": ..}` (ms of CPU per second of audio).
fn protocol_mode(o: &Options) -> Result<(), String> {
    const BLOCK: usize = 320; // 20 ms, like the harness's workers
    if o.eco {
        if let Err(e) = process::economize() {
            note!("warning: {e}");
        }
    }
    let env = ort_environment(o)?;
    let mut trigger = new_trigger(o, &env, true)?;
    let mut cmd = new_comando(o, &env)?;
    if o.eco {
        process::trim_memory();
    }
    // after the trim: the pages of the speech model must stay in memory
    let mut cmd_out = if cmd.is_some() { Some(CommandOut::new(o, &env, None)?) } else { None };
    send("{\"pronto\": true}")?;
    let mut input = std::io::stdin().lock();
    let mut bytes = [0u8; BLOCK * 2];
    let mut block = [0i16; BLOCK];
    let (mut pos, mut spent, mut spent_cmd) = (0u64, Duration::ZERO, Duration::ZERO);
    let mut next_status = 10 * RATE as u64;
    let ended = loop {
        if let Err(e) = input.read_exact(&mut bytes) {
            // the normal end leaves nothing to read, or an incomplete block
            break if e.kind() == std::io::ErrorKind::UnexpectedEof { Ok(()) } else { Err(format!("stdin: {e}")) };
        }
        for (s, b) in block.iter_mut().zip(bytes.chunks_exact(2)) {
            *s = i16::from_le_bytes([b[0], b[1]]);
        }
        pos += BLOCK as u64;
        let t0 = Instant::now();
        let (_, det) = trigger.process(&block)?;
        spent += t0.elapsed();
        if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
            let t1 = Instant::now();
            let evs = c.feed(&block)?;
            spent_cmd += t1.elapsed();
            for ev in evs {
                w.emit(ev)?;
            }
        }
        if let Some(d) = det {
            send(&detection(&d))?;
            if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
                let t1 = Instant::now();
                let evs = c.trigger(d.pos, d.repeated)?;
                spent_cmd += t1.elapsed();
                for ev in evs {
                    w.emit(ev)?;
                }
            }
        } else if let (Some(at), Some(c), Some(w)) = (trigger.too_soon, cmd.as_mut(), cmd_out.as_mut()) {
            for ev in c.trigger_too_soon(at)? {
                w.emit(ev)?;
            }
        }
        if pos >= next_status {
            next_status += 10 * RATE as u64;
            let secs = pos as f64 / RATE as f64;
            let ms = 1000.0 * spent.as_secs_f64() / secs;
            if cmd.is_some() {
                let mc = 1000.0 * spent_cmd.as_secs_f64() / secs;
                send(&format!("{{\"status\": true, \"ms_por_s\": {:?}, \"ms_por_s_comando\": {:?}}}", round_to(ms, 2), round_to(mc, 2)))?;
            } else {
                send(&format!("{{\"status\": true, \"ms_por_s\": {:?}}}", round_to(ms, 2)))?;
            }
        }
    };
    if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
        if let Some(ev) = c.end(turno::Reason::End) {
            w.emit(ev)?;
        }
        w.finish();
    }
    ended
}

// ---------------------------------------------------------------- --mic

/// --record: an error ends the recording, not the listening.
fn record(recorder: &mut Option<wav::Recorder>, block: &[i16]) {
    if let Some(Err(e)) = recorder.as_mut().map(|g| g.write(block)) {
        note!("{} --record stopped: {e}", process::now());
        *recorder = None;
    }
}

/// The audio has a gap here: the command in progress, if there is one, ends with what was already said.
fn lose(cmd: &mut Option<turno::Comando>, out: &mut Option<CommandOut>) -> Result<(), String> {
    if let (Some(c), Some(w)) = (cmd, out) {
        if let Some(ev) = c.end(turno::Reason::Lost) {
            w.emit(ev)?;
        }
    }
    Ok(())
}

/// Notices a microphone that gives nothing but zeros: on mute, or a headset that cuts the noise while nobody speaks.
#[derive(Default)]
struct Mute {
    seconds: f64,
    told: bool,
}

impl Mute {
    const MINUTES: u32 = 10;

    /// True once, after 10 min of zeros, and again only after sound came back.
    fn heard(&mut self, x: &[f32], rate: u32) -> bool {
        if x.iter().any(|&s| s != 0.0) {
            *self = Mute::default();
            return false;
        }
        self.seconds += x.len() as f64 / rate as f64;
        let tell = !self.told && self.seconds >= 60.0 * Mute::MINUTES as f64;
        self.told |= tell;
        tell
    }
}

fn mic_mode(o: &Options, selector: Option<capture::Selector>) -> Result<(), String> {
    // without --comando it only shows or collects detections (--mine), and may run next to the assistant
    if o.comando && !process::take_name("luna_engine_mic_comando") {
        return Err("luna_engine --mic --comando (or --texto) is already running, and both would do every command".into());
    }
    if o.eco {
        if let Err(e) = process::economize() {
            note!("warning: {e}");
        }
    }
    let env = ort_environment(o)?;
    let mut trigger = new_trigger(o, &env, false)?;
    let mut cmd = new_comando(o, &env)?;
    let mut cmd_out = if cmd.is_some() { Some(CommandOut::new(o, &env, None)?) } else { None };
    note!("{} model {} loaded; threshold {}", process::now(), o.model.display(), o.threshold);
    let mut audio16 = Vec::with_capacity(2 * FRAME);
    let mut block: Vec<i16> = Vec::with_capacity(2 * FRAME);
    let (mut glitches, mut last_warning) = (0u64, None);
    let (mut dropped, mut told, mut last_dropped) = (0f64, 0f64, None);
    let mut selector = selector.unwrap_or(capture::Selector::Default);
    let (mut mute, mut heard_last) = (Mute::default(), None);
    let (mut to_record, mut recorder) = (o.record.as_ref(), None);
    let mut miner = match &o.mine {
        Some(p) => {
            note!("{} mining into {} (saves scores >= {})", process::now(), p.display(), o.collect);
            Some(mining::Miner::new(p, o.collect, o.threshold, &o.model)?)
        }
        None => None,
    };
    loop {
        let mut cap = match capture::open(&selector) {
            Ok(c) => c,
            Err(e) if capture::no_such_index(&selector) => return Err(e),
            Err(e) => {
                note!("{} microphone unavailable: {e}; retrying in 5 s", process::now());
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        };
        note!("{} listening: {} ({} Hz, {} channel(s))", process::now(), cap.name, cap.rate, cap.channels);
        if let Some(doubt) = &cap.doubt {
            note!("{} warning: {doubt}", process::now());
        }
        if let (false, Some(id)) = (matches!(selector, capture::Selector::Default), &cap.id) {
            selector = capture::Selector::Id(id.clone(), cap.name.clone());
        }
        if heard_last.replace(cap.name.clone()).is_some_and(|last| last != cap.name) {
            mute = Mute::default(); // another microphone, with minutes of its own
        }
        // only now: a microphone that does not open must not leave an empty file, in the way of the next try
        if let Some(file) = to_record.take() {
            recorder = Some(wav::Recorder::create(file).map_err(|e| format!("--record: {e}"))?);
        }
        let mut res = (cap.rate as usize != RATE).then(|| resample::Resampler::new(cap.rate));
        trigger.reset();
        let (mut window_max, mut window_samples) = (0f32, 0usize);
        let mut samples_since_open = 0usize;
        loop {
            // at most every 10 s, but what was lost in between is told too
            if dropped > told && last_dropped.is_none_or(|t: Instant| t.elapsed() >= Duration::from_secs(10)) {
                note!(
                    "{} audio lost: the engine was held up for more than 5 s, by other programs or by text \
                     selected in its window; total: {dropped:.1} s",
                    process::now()
                );
                (told, last_dropped) = (dropped, Some(Instant::now()));
            }
            match cap.inbox.next(Duration::from_secs(5)) {
                Ok(capture::Message::Audio(x)) => {
                    if mute.heard(&x, cap.rate) {
                        note!(
                            "{} only digital silence from {} for {} min: normal in a headset that cuts the noise while \
                             nobody speaks; if somebody spoke, see if the microphone is on mute",
                            process::now(),
                            cap.name,
                            Mute::MINUTES
                        );
                    }
                    audio16.clear();
                    match res.as_mut() {
                        Some(r) => r.process(&x, &mut audio16),
                        None => audio16.extend_from_slice(&x),
                    }
                    block.clear();
                    block.extend(audio16.iter().map(|&v| resample::to_i16(v)));
                    let (score, det) = trigger.process(&block)?;
                    record(&mut recorder, &block);
                    if let Some(Err(e)) = miner.as_mut().map(|m| m.feed(&block, score)) {
                        note!("{} --mine could not write: {e}", process::now());
                    }
                    // 2 s after opening the microphone, give back the pages used only while loading
                    // (model, ORT, WASAPI): the working set drops from ~46 to ~19 MB and stays there.
                    // Not with --texto: the 3 GB of the speech model would leave memory too
                    if samples_since_open < 2 * RATE {
                        samples_since_open += block.len();
                        if samples_since_open >= 2 * RATE && o.eco && !o.texto {
                            process::trim_memory();
                        }
                    }
                    if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
                        for ev in c.feed(&block)? {
                            w.emit(ev)?;
                        }
                    }
                    if let Some(d) = det {
                        if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
                            send(&detection(&d))?; // here stdout is for JSON lines
                            for ev in c.trigger(d.pos, d.repeated)? {
                                w.emit(ev)?;
                            }
                        } else {
                            let t = d.pos as f64 / RATE as f64;
                            send(&format!("{} detection score={:.2} (t={t:.2} s)", process::now(), d.score))?;
                        }
                    } else if let (Some(at), Some(c), Some(w)) = (trigger.too_soon, cmd.as_mut(), cmd_out.as_mut()) {
                        for ev in c.trigger_too_soon(at)? {
                            w.emit(ev)?;
                        }
                    }
                    if o.verbose {
                        window_max = window_max.max(score);
                        window_samples += block.len();
                        if window_samples >= 10 * RATE {
                            note!("{} max score 10 s: {:.3} (glitches: {glitches})", process::now(), window_max);
                            (window_max, window_samples) = (0.0, 0);
                        }
                    }
                }
                Ok(capture::Message::Dropped(n)) => dropped += n as f64 / cap.rate as f64,
                Ok(capture::Message::Stopped(ms)) => {
                    let s = ms as f64 / 1000.0;
                    note!("{} no audio for {s:.0} s (the computer was asleep?); listening again", process::now());
                    lose(&mut cmd, &mut cmd_out)?;
                    res = (cap.rate as usize != RATE).then(|| resample::Resampler::new(cap.rate));
                    trigger.reset();
                }
                Ok(capture::Message::Glitch) => {
                    glitches += 1;
                    if last_warning.is_none_or(|t: Instant| t.elapsed() >= Duration::from_secs(60)) {
                        note!("{} audio glitch (WASAPI discontinuity); total: {glitches}", process::now());
                        last_warning = Some(Instant::now());
                    }
                }
                Ok(capture::Message::Error(e)) => {
                    note!("{} capture error: {e}; reopening", process::now());
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    note!("{} no audio for 5 s; reopening", process::now());
                    break;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        lose(&mut cmd, &mut cmd_out)?;
        drop(cap);
        std::thread::sleep(Duration::from_secs(2));
    }
}

fn main() {
    let r = read_options(std::env::args().skip(1).collect()).and_then(|mut o| match std::mem::replace(&mut o.mode, Mode::List) {
        Mode::List => capture::list(),
        Mode::Mic(sel) => mic_mode(&o, sel),
        Mode::Wav(file) => wav_mode(&o, &file),
        Mode::Protocol => protocol_mode(&o),
    });
    if let Err(e) = r {
        note!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_silent_microphone_is_told_once_until_sound_comes_back() {
        let mut mute = Mute::default();
        let mut minutes = |n, value: f32| (0..n).filter(|_| mute.heard(&[value; 6000], 100)).count();
        assert_eq!(minutes(9, 0.0), 0);
        assert_eq!(minutes(1, 0.0), 1);
        assert_eq!(minutes(100, 0.0), 0);
        assert_eq!(minutes(1, 1e-6), 0);
        assert_eq!(minutes(9, 0.0), 0);
        assert_eq!(minutes(20, 0.0), 1);
    }

    fn options(line: &str) -> Result<Options, String> {
        read_options(line.split(' ').map(String::from).collect())
    }

    #[test]
    fn what_would_leave_no_file_is_refused() {
        for line in [
            "--wav a.wav --record r.wav",
            "--wav a.wav --comando --mine d",
            "--wav a.wav --texto --json j",
            "--wav a.wav --wav b.wav",
            "--mic A50 --wav a.wav",
            "--mic --comando --out d --no-wav",
        ] {
            assert!(options(line).is_err(), "{line}");
        }
        for line in ["--mic --record r.wav --texto --mine d", "--wav a.wav --mine d --json j", "--mic A50 --no-wav"] {
            assert!(options(line).is_ok(), "{line}");
        }
        assert!(options("--protocol --record r.wav --mine d --json j --verbose --tail-s 1 --out d --no-wav").is_ok());
    }

    /// The options in the --help below the line of this one, further to the right.
    fn below(option: &str) -> Vec<&'static str> {
        let after = HELP.split_once(&format!("\n  {option} ")).unwrap().1;
        let lines = after.lines().skip(1).take_while(|l| !l.starts_with("  --"));
        lines.filter_map(|l| l.trim_start().split(' ').next().filter(|w| w.starts_with("--"))).collect()
    }

    #[test]
    fn the_options_of_comando_and_texto_say_that_they_need_it() {
        let (alone, comando) = (options("--wav a.wav").unwrap(), options("--wav a.wav --comando").unwrap());
        assert!(below("--comando").len() > 20 && below("--texto").len() == 2);
        for op in below("--comando").into_iter().filter(|&op| op != "--no-trigger") {
            assert!(needs(&alone, op).is_some(), "{op}");
            assert_eq!(needs(&comando, op), None, "{op}");
        }
        for op in below("--texto") {
            assert!(needs(&comando, op).is_some(), "{op}");
        }
    }

    #[test]
    fn a_failure_ends_only_the_recording() {
        let path = std::env::temp_dir().join(format!("luna_record_{}.wav", std::process::id()));
        let mut recorder = Some(wav::Recorder::create(&path).unwrap());
        record(&mut recorder, &[1; 160]);
        assert!(recorder.is_some());
        let other = std::fs::File::open(&path).unwrap();
        other.lock().unwrap(); // as another program could: writing to the file is now an error
        record(&mut recorder, &[2; 160]);
        assert!(recorder.is_none());
        drop(other);
        assert_eq!(wav::read(&path).unwrap().0, [1; 160]);
        std::fs::remove_file(path).unwrap();
    }
}
