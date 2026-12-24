//! luna_vad — cuts spoken commands out of 16 kHz audio with Silero VAD + Smart Turn v3.2.
//!
//! The listening starts already "triggered" (as if the wake word had just been heard):
//!   luna_vad --wav file.wav     offline; one JSON line per event and a summary at the end
//!   luna_vad --stdin            raw 16 kHz mono int16 on stdin, JSON lines on stdout as they happen
//!                               (--continuous: starts listening again after every command)

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use luna_common::files::part_file;
use luna_common::onnx::{environment, open_session};
use luna_common::{note, round_to, send};
use luna_vad::lines::Lines;
use luna_vad::{Cutter, Cut, Event, Params, RATE, Reason, SileroVad, SmartTurn, resample, wav};

const DEFAULT_VAD_MODEL: &str = "models/silero_vad_16k_op15.onnx";
const DEFAULT_TURN_MODEL: &str = "models/smart-turn-v3.2-cpu.onnx";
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
    continuous: bool,
}

const HELP: &str = "\
usage: luna_vad (--wav FILE.wav | --stdin) [options]
  Starts already listening for a command (as right after the wake word) and prints JSON lines:
  {\"speech_start\"...}, {\"short_waiting\"...}, {\"partial\"...} (long speech, in pieces) and
  {\"command\": true, \"reason\": \"turn|silence|background|max|no_speech|end\", \"wav\": ...}
  (background: only background, like a TV, was left; end: the audio ended).
  --wav FILE        offline (mono int16 WAV; other rates are resampled to 16 kHz); summary at the end
  --stdin           raw 16 kHz mono int16 on stdin
    --continuous    starts listening again after every command (otherwise stops after the first)
  --ort DLL         onnxruntime.dll (default: ORT_DYLIB_PATH, the exe folder, then this repository)
  --out DIR         folder for the command WAVs (default: commands); --no-wav writes none
  --keep N          keeps the N newest commands in --out (default 50), up to 500 MB; other WAVs there are not touched
  --turn-threshold P   Smart Turn probability that ends the command (default 0.95)
  --pause-ms MS        silence that asks Smart Turn (default 250)
  --reask-ms A,B       further asks in the same pause (default 500; \"none\" for none)
  --long-silence-ms MS ends without Smart Turn after this silence (default 2000)
  --story-after-s S    past this much speech (a story), the pauses below end it instead (default 6)
  --story-pause-ms MS  first Smart Turn ask in a story (default 1000)
  --story-reask-ms A,B further asks in a story (default 1500; \"none\" for none)
  --story-silence-ms MS ends a story without Smart Turn after this silence (default 3000)
  --min-speech-ms MS   speech that opens the command (default 100, which is 128 in the VAD's 32 ms blocks)
  --min-command-ms MS  a command with less speech than this waits: more speech joins it, else it is
                       delivered after --long-silence-ms (default 450; 0 turns it off). A piece of a long
                       speech also waits for this much speech after it
  --pre-pad-ms MS      margin kept before the speech in the WAV (default 300)
  --turn-pre-ms MS     audio before the speech that Smart Turn sees (default 100)
  --wait-s S           no speech this long: gives up with no_speech (default 4)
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
  --tail-s S        (--wav) silence added after the file (default 3)
  --trim-end-ms MS  (--wav) drops the end of the file (e.g. the click of the key that stopped it)
  --version         prints the version";

fn main() {
    if let Err(e) = run() {
        note!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let o = read_options(std::env::args().skip(1).collect())?;
    let env = environment("luna_vad", o.ort.clone())?;
    let vad = SileroVad::open(open_session(&env, &o.vad_model)?)?;
    let turn = SmartTurn::open(open_session(&env, &o.turn_model)?)?;
    let cmd = Cutter::new(vad, turn, o.params.clone());
    match &o.mode {
        Mode::Wav(f) => wav_mode(&o, cmd, f),
        Mode::Stdin => stdin_mode(&o, cmd),
    }
}

fn read_options(args: Vec<String>) -> Result<Options, String> {
    let mut a = args.into_iter();
    let mut mode = None;
    let mut used: Vec<String> = Vec::new();
    let mut o = Options {
        mode: Mode::Stdin,
        ort: None,
        vad_model: part_file("vad", DEFAULT_VAD_MODEL),
        turn_model: part_file("vad", DEFAULT_TURN_MODEL),
        out_dir: Some(PathBuf::from("commands")),
        keep: 50,
        params: Params::default(),
        tail_s: 3.0,
        trim_end_ms: 0,
        continuous: false,
    };
    let value = |a: &mut std::vec::IntoIter<String>, op: &str| a.next().ok_or_else(|| format!("{op} needs a value"));
    let number = |s: String, op: &str| {
        let n = s.parse::<f32>().ok().filter(|n| n.is_finite() && *n >= 0.0);
        n.ok_or_else(|| format!("{op} must be a number, 0 or more"))
    };
    let keep = |s: String| {
        let n = s.parse().ok().filter(|&n| n > 0);
        n.ok_or("--keep must be a whole number, 1 or more (--no-wav keeps none)")
    };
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
        used.push(arg.clone());
        match arg.as_str() {
            "--wav" => mode = Some(Mode::Wav(value(&mut a, "--wav")?.into())),
            "--stdin" => mode = Some(Mode::Stdin),
            "--continuous" => o.continuous = true,
            "--ort" => o.ort = Some(value(&mut a, "--ort")?.into()),
            "--vad-model" => o.vad_model = value(&mut a, "--vad-model")?.into(),
            "--turn-model" => o.turn_model = value(&mut a, "--turn-model")?.into(),
            "--out" => o.out_dir = Some(value(&mut a, "--out")?.into()),
            "--no-wav" => o.out_dir = None,
            "--keep" => o.keep = keep(value(&mut a, "--keep")?)?,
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
            "--far-db" => p.far_db = number(value(&mut a, "--far-db")?, "--far-db")?,
            "--far-s" => p.far_s = number(value(&mut a, "--far-s")?, "--far-s")?,
            "--vad-threshold" => {
                p.threshold = number(value(&mut a, "--vad-threshold")?, "--vad-threshold")?;
                p.neg_threshold = (p.threshold - 0.15).max(0.01);
            }
            "--tail-s" => o.tail_s = number(value(&mut a, "--tail-s")?, "--tail-s")?.min(3600.0),
            "--trim-end-ms" => o.trim_end_ms = number(value(&mut a, "--trim-end-ms")?, "--trim-end-ms")? as u32,
            "-h" | "--help" => {
                send(HELP)?;
                std::process::exit(0);
            }
            "--version" => {
                send(concat!("luna_vad ", env!("CARGO_PKG_VERSION")))?;
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{HELP}")),
        }
    }
    o.mode = mode.ok_or_else(|| HELP.to_string())?;
    o.params.check()?;
    for ignored in unused(&o.mode, &used)? {
        note!("warning: {ignored}");
    }
    Ok(o)
}

/// What to say about the options that do nothing here; an error if work would be lost.
fn unused(mode: &Mode, used: &[String]) -> Result<Vec<String>, String> {
    let has = |op: &str| used.iter().any(|u| u == op);
    if used.iter().filter(|u| ["--wav", "--stdin"].contains(&u.as_str())).count() > 1 {
        return Err("one --wav or --stdin at a time".into());
    }
    if has("--out") && has("--no-wav") {
        return Err("--out writes the WAVs and --no-wav does not: choose one".into());
    }
    if has("--continuous") && matches!(mode, Mode::Wav(_)) {
        return Err("--continuous needs --stdin: --wav stops after the first command".into());
    }
    let mut ignored = Vec::new();
    for op in ["--tail-s", "--trim-end-ms"] {
        if has(op) && matches!(mode, Mode::Stdin) {
            ignored.push(format!("{op} does nothing without --wav"));
        }
    }
    if has("--keep") && has("--no-wav") {
        ignored.push("--keep does nothing with --no-wav".into());
    }
    Ok(ignored)
}

/// The lines of the events. The WAVs are named after `stem` and the position.
fn output(o: &Options, stem: String) -> Result<Lines, String> {
    let folder = o.out_dir.as_ref().map(|d| wav::Folder::open(d, o.keep)).transpose()?;
    let name = move |c: &Cut| format!("{stem}_{:07}ms", c.start * 1000 / RATE as u64);
    Ok(Lines::new(folder, name, |text| note!("warning: {text}")))
}

// ---------------------------------------------------------------- modes

fn wav_mode(o: &Options, mut cmd: Cutter, file: &Path) -> Result<(), String> {
    let (mut audio, rate) = wav::read(file)?;
    if rate as usize != RATE {
        let mut r = resample::Resampler::new(rate);
        let x: Vec<f32> = audio.iter().map(|&v| v as f32 / 32768.0).collect();
        let mut y = Vec::with_capacity(audio.len() * RATE / rate as usize + BLOCK);
        for block in x.chunks((rate as usize * 80 / 1000).max(1)) {
            r.process(block, &mut y);
        }
        audio = y.into_iter().map(resample::to_i16).collect();
        note!("(resampled from {rate} Hz to 16 kHz)");
    }
    let trim = (o.trim_end_ms as usize * RATE / 1000).min(audio.len());
    audio.truncate(audio.len() - trim);
    audio.extend(std::iter::repeat_n(0i16, (o.tail_s.max(0.0) * RATE as f32) as usize));
    let stem = file.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out = output(o, stem)?;
    let mut spent = Duration::ZERO;
    let mut done = false;
    for ev in cmd.trigger(0, false)? {
        send(&out.line(&ev))?;
    }
    for block in audio.chunks_exact(BLOCK) {
        let t0 = Instant::now();
        let evs = cmd.feed(block)?;
        spent += t0.elapsed();
        for ev in evs {
            done |= matches!(ev, Event::Command { .. });
            send(&out.line(&ev))?;
        }
        if done {
            break;
        }
    }
    if let Some(ev) = cmd.end(Reason::End) {
        send(&out.line(&ev))?;
    }
    let dur = cmd.pos as f64 / RATE as f64;
    let (calls, skipped) = cmd.vad_counts();
    send(&format!(
        "{{\"summary\": true, \"dur_s\": {:?}, \"ms_per_s\": {:?}, \"vad_calls\": {calls}, \"vad_skipped\": {skipped}, \"turn_asks\": {}, \"ms_per_ask\": {:?}}}",
        round_to(dur, 2),
        round_to(1000.0 * spent.as_secs_f64() / dur.max(1e-9), 2),
        cmd.turn_asks,
        round_to(1000.0 * cmd.turn_spent.as_secs_f64() / cmd.turn_asks.max(1) as f64, 1)
    ))?;
    Ok(())
}

fn stdin_mode(o: &Options, mut cmd: Cutter) -> Result<(), String> {
    let start = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let mut out = output(o, format!("stdin_{start}-{}", std::process::id()))?;
    send("{\"ready\": true}")?;
    for ev in cmd.trigger(0, false)? {
        send(&out.line(&ev))?;
    }
    let mut input = std::io::stdin().lock();
    let mut bytes = [0u8; BLOCK * 2];
    let mut block = [0i16; BLOCK];
    loop {
        if let Err(e) = input.read_exact(&mut bytes) {
            if let Some(ev) = cmd.end(Reason::End) {
                send(&out.line(&ev))?;
            }
            return if e.kind() == std::io::ErrorKind::UnexpectedEof { Ok(()) } else { Err(format!("stdin: {e}")) };
        }
        for (s, b) in block.iter_mut().zip(bytes.chunks_exact(2)) {
            *s = i16::from_le_bytes([b[0], b[1]]);
        }
        let mut done = false;
        for ev in cmd.feed(&block)? {
            done |= matches!(ev, Event::Command { .. });
            send(&out.line(&ev))?;
        }
        if done {
            if !o.continuous {
                return Ok(());
            }
            let pos = cmd.pos;
            for ev in cmd.trigger(pos, false)? {
                send(&out.line(&ev))?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_option_that_does_nothing_is_not_silent() {
        let read = |line: &str| read_options(line.split(' ').map(String::from).collect());
        for lost in ["--wav a.wav --continuous", "--wav a.wav --wav b.wav", "--stdin --wav a.wav", "--stdin --no-wav --out x"] {
            assert!(read(lost).is_err(), "{lost}");
        }
        for fine in ["--wav a.wav --tail-s 1 --out --continuous", "--stdin --continuous --no-wav --keep 9 --tail-s 1"] {
            assert!(read(fine).is_ok(), "{fine}");
        }
        let ignored = |mode, used: &[&str]| unused(&mode, &used.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        assert_eq!(ignored(Mode::Stdin, &["--stdin", "--tail-s"]), ["--tail-s does nothing without --wav"]);
        assert_eq!(ignored(Mode::Stdin, &["--stdin", "--no-wav", "--keep"]), ["--keep does nothing with --no-wav"]);
        assert!(ignored(Mode::Wav("a".into()), &["--wav", "--tail-s", "--trim-end-ms", "--keep"]).is_empty());
    }
}
