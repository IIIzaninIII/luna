//! luna_vad — cuts spoken commands out of 16 kHz audio with Silero VAD + Smart Turn v3.2.
//!
//! The listening starts already "triggered" (as if the wake word had just been heard):
//!   luna_vad --wav file.wav     offline; one JSON line per event and a summary at the end
//!   luna_vad --stdin            raw 16 kHz mono int16 on stdin, JSON lines on stdout as they happen
//!                               (--continuo: starts listening again after every command)

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use luna_vad::{Comando, Cut, Event, Params, RATE, SileroVad, SmartTurn, resample, wav};
use ort::session::Session;

const DEFAULT_VAD_MODEL: &str = "models/silero_vad_16k_op15.onnx";
const DEFAULT_TURN_MODEL: &str = "models/smart-turn-v3.2-cpu.onnx";
/// onnxruntime.dll of the livekit-wakeword venv, relative to the folder that holds this repository.
const ORT_VENV: &str = "livekit-wakeword/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll";
/// 20 ms blocks, the same as luna_engine --protocol.
const BLOCK: usize = 320;

enum Mode {
    Wav(PathBuf),
    Stdin,
}

struct Options {
    mode: Mode,
    ort: Option<PathBuf>,
    vad_model: PathBuf,
    turn_model: PathBuf,
    out_dir: Option<PathBuf>,
    keep: usize,
    params: Params,
    tail_s: f32,
    trim_end_ms: u32,
    continuo: bool,
}

const HELP: &str = "\
usage: luna_vad (--wav FILE.wav | --stdin) [options]
  Starts already listening for a command (as right after the wake word) and prints JSON lines:
  {\"fala_inicio\"...}, {\"curto_em_espera\"...}, {\"parcial\"...} (long speech, in pieces) and
  {\"comando\": true, \"motivo\": \"turno|silencio|max|sem_fala\", \"wav\": ...}.
  --wav FILE        offline (mono int16 WAV; other rates are resampled to 16 kHz); summary at the end
  --stdin           raw 16 kHz mono int16 on stdin
    --continuo      starts listening again after every command (otherwise stops after the first)
  --ort DLL         onnxruntime.dll (default: ORT_DYLIB_PATH, the exe folder, then the livekit-wakeword
                    venv next to this repository)
  --out DIR         folder for the command WAVs (default: comandos); --no-wav writes none
  --keep N          keeps the N newest WAVs in --out (default 50)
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
                       delivered after --long-silence-ms (default 450; 0 turns it off)
  --pre-pad-ms MS      margin kept before the speech in the WAV (default 300)
  --turn-pre-ms MS     audio before the speech that Smart Turn sees (default 100)
  --wait-s S           no speech this long: gives up with sem_fala (default 4)
  --max-s S            longest command (default 0: no limit)
  --piece-s S          long speech comes in pieces: from S into a piece, the next pause cuts it (default 15)
  --piece-max-s S      with no pause, cuts at the quietest moment by S (default 25)
  --vad-threshold P    speech threshold (default 0.5; leaves speech below P - 0.15)
  --vad-model X / --turn-model X   (default models/silero_vad_16k_op15.onnx,
                    models/smart-turn-v3.2-cpu.onnx)
  --tail-s S        (--wav) silence added after the file (default 3)
  --trim-end-ms MS  (--wav) drops the end of the file (e.g. the click of the key that stopped it)";

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let o = read_options()?;
    let env = ort_environment(&o)?;
    let vad = SileroVad::open(open_session(&env, &o.vad_model)?)?;
    let turn = SmartTurn::open(open_session(&env, &o.turn_model)?)?;
    let cmd = Comando::new(vad, turn, o.params.clone());
    match &o.mode {
        Mode::Wav(f) => wav_mode(&o, cmd, f),
        Mode::Stdin => stdin_mode(&o, cmd),
    }
}

fn read_options() -> Result<Options, String> {
    let mut a = std::env::args().skip(1);
    let mut mode = None;
    let mut o = Options {
        mode: Mode::Stdin,
        ort: None,
        vad_model: default_file(DEFAULT_VAD_MODEL),
        turn_model: default_file(DEFAULT_TURN_MODEL),
        out_dir: Some(PathBuf::from("comandos")),
        keep: 50,
        params: Params::default(),
        tail_s: 3.0,
        trim_end_ms: 0,
        continuo: false,
    };
    let value = |a: &mut std::iter::Skip<std::env::Args>, op: &str| a.next().ok_or_else(|| format!("{op} needs a value"));
    let number = |s: String, op: &str| s.parse::<f32>().map_err(|_| format!("{op} must be a number"));
    let list = |s: String, op: &str| -> Result<Vec<u32>, String> {
        if s == "none" {
            return Ok(Vec::new());
        }
        let mut v = s.split(',').map(|x| number(x.trim().to_string(), op).map(|n| n as u32)).collect::<Result<Vec<_>, _>>()?;
        v.sort_unstable();
        Ok(v)
    };
    while let Some(arg) = a.next() {
        let p = &mut o.params;
        match arg.as_str() {
            "--wav" => mode = Some(Mode::Wav(value(&mut a, "--wav")?.into())),
            "--stdin" => mode = Some(Mode::Stdin),
            "--continuo" => o.continuo = true,
            "--ort" => o.ort = Some(value(&mut a, "--ort")?.into()),
            "--vad-model" => o.vad_model = value(&mut a, "--vad-model")?.into(),
            "--turn-model" => o.turn_model = value(&mut a, "--turn-model")?.into(),
            "--out" => o.out_dir = Some(value(&mut a, "--out")?.into()),
            "--no-wav" => o.out_dir = None,
            "--keep" => o.keep = number(value(&mut a, "--keep")?, "--keep")?.max(1.0) as usize,
            "--turn-threshold" => p.turn_threshold = number(value(&mut a, "--turn-threshold")?, "--turn-threshold")?,
            "--pause-ms" => p.pause_ms = number(value(&mut a, "--pause-ms")?, "--pause-ms")? as u32,
            "--reask-ms" => p.reasks_ms = list(value(&mut a, "--reask-ms")?, "--reask-ms")?,
            "--long-silence-ms" => p.long_silence_ms = number(value(&mut a, "--long-silence-ms")?, "--long-silence-ms")? as u32,
            "--story-after-s" => p.story_after_s = number(value(&mut a, "--story-after-s")?, "--story-after-s")?,
            "--story-pause-ms" => p.story_pause_ms = number(value(&mut a, "--story-pause-ms")?, "--story-pause-ms")? as u32,
            "--story-reask-ms" => p.story_reasks_ms = list(value(&mut a, "--story-reask-ms")?, "--story-reask-ms")?,
            "--story-silence-ms" => {
                p.story_silence_ms = number(value(&mut a, "--story-silence-ms")?, "--story-silence-ms")? as u32
            }
            "--min-speech-ms" => p.min_speech_ms = number(value(&mut a, "--min-speech-ms")?, "--min-speech-ms")? as u32,
            "--min-command-ms" => p.min_command_ms = number(value(&mut a, "--min-command-ms")?, "--min-command-ms")? as u32,
            "--pre-pad-ms" => p.pre_pad_ms = number(value(&mut a, "--pre-pad-ms")?, "--pre-pad-ms")? as u32,
            "--turn-pre-ms" => p.turn_pre_ms = number(value(&mut a, "--turn-pre-ms")?, "--turn-pre-ms")? as u32,
            "--wait-s" => p.wait_s = number(value(&mut a, "--wait-s")?, "--wait-s")?,
            "--max-s" => p.max_s = number(value(&mut a, "--max-s")?, "--max-s")?,
            "--piece-s" => p.piece_s = number(value(&mut a, "--piece-s")?, "--piece-s")?,
            "--piece-max-s" => p.piece_max_s = number(value(&mut a, "--piece-max-s")?, "--piece-max-s")?,
            "--vad-threshold" => {
                p.threshold = number(value(&mut a, "--vad-threshold")?, "--vad-threshold")?;
                p.neg_threshold = (p.threshold - 0.15).max(0.01);
            }
            "--tail-s" => o.tail_s = number(value(&mut a, "--tail-s")?, "--tail-s")?,
            "--trim-end-ms" => o.trim_end_ms = number(value(&mut a, "--trim-end-ms")?, "--trim-end-ms")? as u32,
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{HELP}")),
        }
    }
    o.mode = mode.ok_or_else(|| HELP.to_string())?;
    Ok(o)
}

// ---------------------------------------------------------------- files and ONNX Runtime

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))
}

/// Repository root when running from target/<profile>/luna_vad.exe.
fn repo_dir() -> Option<PathBuf> {
    exe_dir().and_then(|d| d.ancestors().nth(2).map(Path::to_path_buf))
}

/// A file next to the exe if it is there, otherwise in the repository.
fn default_file(rel: &str) -> PathBuf {
    for dir in [exe_dir(), repo_dir()].iter().flatten() {
        let p = dir.join(rel);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(rel)
}

fn ort_path(o: &Options) -> PathBuf {
    if let Some(p) = &o.ort {
        return p.clone();
    }
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        return p.into();
    }
    if let Some(p) = exe_dir().map(|d| d.join("onnxruntime.dll")) {
        if p.exists() {
            return p;
        }
    }
    match repo_dir().and_then(|r| r.parent().map(|b| b.join(ORT_VENV))) {
        Some(p) => p,
        None => PathBuf::from("onnxruntime.dll"),
    }
}

fn ort_environment(o: &Options) -> Result<ort::environment::Environment, String> {
    let dll = ort_path(o);
    ort::init_from(&dll)
        .map_err(|e| format!("load {}: {e}", dll.display()))?
        .with_name("luna_vad")
        .build()
        .map_err(|e| format!("create ORT environment: {e}"))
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
        .with_config_entry("mlas.disable_kleidiai", "1")
        .map_err(f)?
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(f)?;
    session.commit_from_file(model).map_err(|e| format!("open {}: {e}", model.display()))
}

// ---------------------------------------------------------------- modes

fn wav_mode(o: &Options, mut cmd: Comando, file: &Path) -> Result<(), String> {
    let (mut audio, rate) = wav::read(file)?;
    if rate as usize != RATE {
        let mut r = resample::Resampler::new(rate);
        let x: Vec<f32> = audio.iter().map(|&v| v as f32 / 32768.0).collect();
        let mut y = Vec::with_capacity(audio.len() * RATE / rate as usize + BLOCK);
        for block in x.chunks((rate as usize * 80 / 1000).max(1)) {
            r.process(block, &mut y);
        }
        audio = y.into_iter().map(resample::to_i16).collect();
        eprintln!("(resampled from {rate} Hz to 16 kHz)");
    }
    let trim = (o.trim_end_ms as usize * RATE / 1000).min(audio.len());
    audio.truncate(audio.len() - trim);
    audio.extend(std::iter::repeat_n(0i16, (o.tail_s.max(0.0) * RATE as f32) as usize));
    let stem = file.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let out = CommandOut::new(o, stem)?;
    let mut spent = Duration::ZERO;
    let mut done = false;
    for ev in cmd.trigger(0)? {
        println!("{}", out.line(ev)?);
    }
    for block in audio.chunks_exact(BLOCK) {
        let t0 = Instant::now();
        let evs = cmd.feed(block)?;
        spent += t0.elapsed();
        for ev in evs {
            done |= matches!(ev, Event::Command { .. });
            println!("{}", out.line(ev)?);
        }
        if done {
            break;
        }
    }
    let dur = cmd.pos as f64 / RATE as f64;
    let (calls, skipped) = cmd.vad_counts();
    println!(
        "{{\"resumo\": true, \"dur_s\": {:?}, \"ms_por_s\": {:?}, \"vad_chamadas\": {calls}, \"vad_puladas\": {skipped}, \"consultas_turno\": {}, \"ms_por_consulta\": {:?}}}",
        round_to(dur, 2),
        round_to(1000.0 * spent.as_secs_f64() / dur.max(1e-9), 2),
        cmd.turn_asks,
        round_to(1000.0 * cmd.turn_spent.as_secs_f64() / cmd.turn_asks.max(1) as f64, 1)
    );
    Ok(())
}

fn stdin_mode(o: &Options, mut cmd: Comando) -> Result<(), String> {
    let start = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let out = CommandOut::new(o, format!("stdin_{start}"))?;
    let stdout = std::io::stdout();
    let mut stdout = stdout.lock();
    let mut send = |line: String| -> Result<(), String> {
        stdout.write_all(line.as_bytes()).and_then(|_| stdout.write_all(b"\n")).and_then(|_| stdout.flush())
            .map_err(|e| format!("stdout: {e}"))
    };
    send("{\"pronto\": true}".into())?;
    for ev in cmd.trigger(0)? {
        send(out.line(ev)?)?;
    }
    let mut input = std::io::stdin().lock();
    let mut bytes = [0u8; BLOCK * 2];
    let mut block = [0i16; BLOCK];
    loop {
        if let Err(e) = input.read_exact(&mut bytes) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                return Ok(());
            }
            return Err(format!("stdin: {e}"));
        }
        for (s, b) in block.iter_mut().zip(bytes.chunks_exact(2)) {
            *s = i16::from_le_bytes([b[0], b[1]]);
        }
        let mut done = false;
        for ev in cmd.feed(&block)? {
            done |= matches!(ev, Event::Command { .. });
            send(out.line(ev)?)?;
        }
        if done {
            if !o.continuo {
                return Ok(());
            }
            let pos = cmd.pos;
            for ev in cmd.trigger(pos)? {
                send(out.line(ev)?)?;
            }
        }
    }
}

// ---------------------------------------------------------------- output

/// Turns events into JSON lines and writes the command WAVs (keeping the newest --keep).
struct CommandOut {
    dir: Option<PathBuf>,
    keep: usize,
    stem: String,
}

impl CommandOut {
    fn new(o: &Options, stem: String) -> Result<Self, String> {
        if let Some(d) = &o.out_dir {
            std::fs::create_dir_all(d).map_err(|e| format!("create {}: {e}", d.display()))?;
        }
        Ok(CommandOut { dir: o.out_dir.clone(), keep: o.keep, stem })
    }

    fn line(&self, ev: Event) -> Result<String, String> {
        let s = |pos: u64| round_to(pos as f64 / RATE as f64, 3);
        Ok(match ev {
            Event::SpeechStart { at } => format!("{{\"fala_inicio\": true, \"t\": {:?}}}", s(at)),
            Event::Dropped { start, end } => {
                format!("{{\"curto_em_espera\": true, \"inicio_s\": {:?}, \"fim_s\": {:?}}}", s(start), s(end))
            }
            Event::Command { reason, trigger, cut: None } => {
                format!("{{\"comando\": true, \"motivo\": \"{}\", \"gatilho_s\": {:?}}}", reason.name(), s(trigger))
            }
            Event::Partial { trigger, cut: c } => {
                let wav = self.save(&c)?;
                format!(
                    "{{\"parcial\": true, \"parte\": {}, \"inicio_s\": {:?}, \"fim_s\": {:?}, \"dur_s\": {:?}, \"gatilho_s\": {:?}, \"wav\": {wav}}}",
                    c.part,
                    s(c.start),
                    s(c.end),
                    round_to((c.end - c.start) as f64 / RATE as f64, 3),
                    s(trigger)
                )
            }
            Event::Command { reason, trigger, cut: Some(c) } => {
                let wav = self.save(&c)?;
                let st = c.smart_turn.map_or("null".to_string(), |p| format!("{:?}", round_to(p as f64, 3)));
                format!(
                    "{{\"comando\": true, \"parte\": {}, \"inicio_s\": {:?}, \"fim_s\": {:?}, \"dur_s\": {:?}, \"decisao_s\": {:?}, \"motivo\": \"{}\", \"smart_turn\": {st}, \"gatilho_s\": {:?}, \"wav\": {wav}}}",
                    c.part,
                    s(c.start),
                    s(c.end),
                    round_to((c.end - c.start) as f64 / RATE as f64, 3),
                    s(c.decision),
                    reason.name(),
                    s(trigger)
                )
            }
        })
    }

    /// Writes the piece's WAV (when there is an --out folder) and returns its path as JSON.
    fn save(&self, c: &Cut) -> Result<String, String> {
        let Some(d) = &self.dir else { return Ok("null".into()) };
        let path = d.join(format!("{}_{:07}ms.wav", self.stem, c.start * 1000 / RATE as u64));
        wav::Recorder::create(&path)?.write(&c.audio)?;
        self.prune(d);
        Ok(json_text(&path.to_string_lossy()))
    }

    /// Deletes the oldest WAVs beyond --keep.
    fn prune(&self, dir: &Path) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut wavs: Vec<(std::time::SystemTime, PathBuf)> = rd
            .filter_map(|e| e.ok())
            .map(|e| (e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), e.path()))
            .filter(|(_, p)| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("wav")))
            .collect();
        if wavs.len() <= self.keep {
            return;
        }
        wavs.sort();
        for (_, p) in &wavs[..wavs.len() - self.keep] {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Rounds like Python's `round(x, n)` (for ordinary values).
fn round_to(x: f64, places: i32) -> f64 {
    let m = 10f64.powi(places);
    (x * m).round() / m
}

fn json_text(s: &str) -> String {
    let mut r = String::with_capacity(s.len() + 2);
    r.push('"');
    for c in s.chars() {
        match c {
            '"' => r.push_str("\\\""),
            '\\' => r.push_str("\\\\"),
            c if (c as u32) < 0x20 => r.push_str(&format!("\\u{:04x}", c as u32)),
            c => r.push(c),
        }
    }
    r.push('"');
    r
}
