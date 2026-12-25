//! The command line: every option, its default and its help.

use std::path::PathBuf;

use luna_common::files::part_file;
use luna_common::{note, send, settings};
use luna_vad::Params;
use serde_json::{Map, Value};

use crate::capture;

/// Model and threshold in use since 2026-12-19 (evening): r2 at 0.45, trained with real recordings
/// and loud TV (see wakeword/train/ei_luna_r2/RESULTS.md).
/// Before: r1 at 0.4 and 0.45; ei_luna_v2_tts at 0.7; and before that the v1 model at 0.5.
const DEFAULT_MODEL: &str = "models/ei_luna_r2.onnx";
const DEFAULT_THRESHOLD: f32 = 0.45;
/// Voice activity (MIT) and end of turn (BSD-2) for --command and --cascade, from vad/ (see part_file).
const DEFAULT_VAD_MODEL: &str = "models/silero_vad_16k_op15.onnx";
const DEFAULT_TURN_MODEL: &str = "models/smart-turn-v3.2-cpu.onnx";
/// Speech to text (Apache-2.0) for --text (see stt_folder).
const DEFAULT_STT_MODEL: &str = "cohere-2b-int8";

pub enum Mode {
    List,
    Mic(Option<capture::Selector>),
    Wav(PathBuf),
    Protocol,
}

pub struct Options {
    pub mode: Mode,
    pub model: PathBuf,
    pub ort: Option<PathBuf>,
    pub threshold: f32,
    pub json: Option<PathBuf>,
    pub record: Option<PathBuf>,
    pub eco: bool,
    pub verbose: bool,
    pub mine: Option<PathBuf>,
    pub collect: f32,
    pub micro: Option<PathBuf>,
    pub suspect: f32,
    pub command: bool,
    pub cascade: bool,
    pub no_trigger: bool,
    pub vad_model: PathBuf,
    pub turn_model: PathBuf,
    pub text: bool,
    pub stt_model: PathBuf,
    pub names: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub keep: usize,
    pub params: Params,
    pub tail_s: f32,
    pub trim_end_ms: u32,
    pub follow_up_at: Vec<f32>,
}

const HELP: &str = "\
usage: luna_engine (--list | --mic [N | part of the name] | --wav FILE.wav | --protocol) [options]
An option that does nothing with the others given only gets a warning, but --record, --mine and --json, which should
leave a file, are then an error (not in --protocol). So are two of --list, --mic and --wav, and --out with --no-wav.
--mic starts from settings.json, if there is one (Luna.exe writes it), and the options given here win.
  --no-settings     (--mic) as if there were no settings.json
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
  --command         after each detection, Silero VAD + Smart Turn v3.2 cut the spoken command out:
                    JSON lines {\"speech_start\"...} and {\"command\": true, \"reason\": ..., \"wav\": ...}
                    (--protocol, --mic, --wav); with --mic, only one at a time, and the line \"follow_up S\" on stdin
                    listens for S seconds with no \"ei luna\": {\"follow_up_open\"...}, and what is said has
                    \"follow_up\": true, or \"called_later\": true if \"ei luna\" comes in the middle. It takes a voice
                    about as loud as the last command's (--far-db), for up to 10 s
    --out DIR       folder for the command WAVs (default: commands); --no-wav writes none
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
    --follow-up-at S,S (--wav) at these seconds, listens for 5 s with no \"ei luna\", as stdin asks in --mic
  --text            --command, and after each piece a JSON line with what was said, from Cohere Transcribe 2
                    on the CPU: {\"transcript\": true, \"final\": .., \"text\": .., \"confidence\": ..}
                    (\"doubtful\": probably noise, or a text that the model, in a loop, never finished; in the last
                    line of a long speech, \"full_text\" has all its pieces and \"failed_parts\" how many
                    are missing or were cut in a loop)
    --stt-model M        folder of the model, or its name in models\\ (default cohere-2b-int8; cohere-nano-int8 is lighter)
    --names FILE         names the text may have, one per line, in UTF-8 (default: names.txt next to the exe or in
                         this repository, if there is one)
  --cascade         Silero VAD always on in front of the wake-word model, which only runs while there is
                    speech (1 s replayed on waking); cannot be used with --micro
  --version         prints the version";

const MODES: [&str; 4] = ["--list", "--mic", "--wav", "--protocol"];

/// Where the option works, if it does nothing with the others given.
fn needs(o: &Options, option: &str) -> Option<&'static str> {
    let (mic, wav) = (matches!(o.mode, Mode::Mic(_)), matches!(o.mode, Mode::Wav(_)));
    let only = match option {
        "--record" | "--verbose" | "--no-settings" if !mic => "with --mic",
        "--no-eco" if !mic && !matches!(o.mode, Mode::Protocol) => "with --mic or --protocol",
        "--json" if !wav || o.command => "with --wav, without --command",
        "--mine" | "--collect" if !mic && (!wav || o.command) => "with --mic, or with --wav without --command",
        "--collect" if o.mine.is_none() => "with --mine",
        "--suspect" if o.micro.is_none() => "with --micro",
        "--model" | "--threshold" | "--micro" | "--cascade" if o.no_trigger => "without --no-trigger",
        "--stt-model" | "--names" if !o.text => "with --text",
        "--vad-model" if !o.command && !o.cascade => "with --command or --cascade",
        "--out" | "--no-wav" | "--keep" | "--turn-threshold" | "--pause-ms" | "--reask-ms" | "--long-silence-ms"
        | "--story-after-s" | "--story-pause-ms" | "--story-reask-ms" | "--story-silence-ms" | "--min-speech-ms"
        | "--min-command-ms" | "--pre-pad-ms" | "--turn-pre-ms" | "--wait-s" | "--max-s" | "--piece-s"
        | "--piece-max-s" | "--far-db" | "--far-s" | "--vad-threshold" | "--turn-model"
            if !o.command =>
        {
            "with --command"
        }
        "--keep" if o.out_dir.is_none() => "without --no-wav",
        "--tail-s" | "--trim-end-ms" | "--follow-up-at" if !wav || !o.command => "with --wav --command",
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

fn defaults() -> Options {
    Options {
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
        command: false,
        cascade: false,
        no_trigger: false,
        vad_model: part_file("vad", DEFAULT_VAD_MODEL),
        turn_model: part_file("vad", DEFAULT_TURN_MODEL),
        text: false,
        stt_model: DEFAULT_STT_MODEL.into(),
        names: None,
        out_dir: Some(PathBuf::from("commands")),
        keep: 50,
        params: Params::default(),
        tail_s: 3.0,
        trim_end_ms: 0,
        follow_up_at: Vec::new(),
    }
}

/// The command line and, for --mic, settings.json before it: what the command line says wins.
pub fn read(args: Vec<String>) -> Result<Options, String> {
    let file = settings::path();
    read_with(args, || {
        let map = settings::read(&file)?;
        if map.is_some() {
            note!("settings: {}", file.display());
        }
        Ok(map)
    })
}

fn read_with(args: Vec<String>, saved: impl FnOnce() -> Result<Option<Map<String, Value>>, String>) -> Result<Options, String> {
    let mut o = defaults();
    let given = apply(&mut o, args.clone())?;
    if matches!(o.mode, Mode::Mic(_)) && !given.iter().any(|g| g == "--no-settings") {
        if let Some(map) = saved()? {
            let (options, unknown) = settings::options(&map);
            if !unknown.is_empty() {
                note!("warning: settings.json: unknown: {}; ignored", unknown.join(", "));
            }
            o = defaults();
            apply(&mut o, options).map_err(|e| format!("settings.json: {e}"))?;
            o.params.check().map_err(|e| format!("settings.json: {e}"))?;
            apply(&mut o, args)?;
            if let (Mode::Mic(mic @ None), Some(name)) = (&mut o.mode, map.get("mic").and_then(Value::as_str)) {
                *mic = Some(name).filter(|n| !n.is_empty()).map(|n| capture::Selector::Name(n.into()));
            }
        }
    }
    o.params.check()?;
    if !given.iter().any(|g| MODES.contains(&g.as_str())) {
        return Err(HELP.to_string());
    }
    if o.cascade && o.micro.is_some() {
        return Err("--cascade and --micro are two different cascades: use one".into());
    }
    if o.no_trigger && !(o.command && matches!(o.mode, Mode::Wav(_))) {
        return Err("--no-trigger only works with --wav --command".into());
    }
    check_options(&o, &given)?;
    Ok(o)
}

/// Changes `o` as the options say, and returns their names.
fn apply(o: &mut Options, args: Vec<String>) -> Result<Vec<String>, String> {
    let mut a = args.into_iter().peekable();
    let mut given = Vec::new();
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
            "--list" => o.mode = Mode::List,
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
                o.mode = Mode::Mic(sel);
            }
            "--wav" => o.mode = Mode::Wav(value(&mut a, "--wav")?.into()),
            "--protocol" => o.mode = Mode::Protocol,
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
            "--command" => o.command = true,
            "--text" => (o.command, o.text) = (true, true),
            "--stt-model" => o.stt_model = value(&mut a, "--stt-model")?.into(),
            "--names" => o.names = Some(value(&mut a, "--names")?.into()),
            "--cascade" => o.cascade = true,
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
            "--follow-up-at" => {
                let v = value(&mut a, "--follow-up-at")?;
                o.follow_up_at = v.split(',').map(|x| number(x.trim().into(), "--follow-up-at")).collect::<Result<_, _>>()?;
                o.follow_up_at.sort_by(f32::total_cmp);
            }
            "--no-settings" => {}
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
    Ok(given)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(line: &str) -> Result<Options, String> {
        read(line.split(' ').map(String::from).collect())
    }

    #[test]
    fn what_would_leave_no_file_is_refused() {
        for line in [
            "--wav a.wav --record r.wav",
            "--wav a.wav --command --mine d",
            "--wav a.wav --text --json j",
            "--wav a.wav --wav b.wav",
            "--mic A50 --wav a.wav",
            "--mic --command --out d --no-wav",
        ] {
            assert!(options(line).is_err(), "{line}");
        }
        for line in ["--mic --record r.wav --text --mine d", "--wav a.wav --mine d --json j", "--mic A50 --no-wav"] {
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
    fn the_options_of_command_and_text_say_that_they_need_it() {
        let (alone, command) = (options("--wav a.wav").unwrap(), options("--wav a.wav --command").unwrap());
        assert!(below("--command").len() > 20 && below("--text").len() == 2);
        for op in below("--command").into_iter().filter(|&op| op != "--no-trigger") {
            assert!(needs(&alone, op).is_some(), "{op}");
            assert_eq!(needs(&command, op), None, "{op}");
        }
        for op in below("--text") {
            assert!(needs(&command, op).is_some(), "{op}");
        }
    }

    #[test]
    fn when_a_file_has_follow_ups() {
        assert_eq!(options("--wav a.wav --command --follow-up-at 12.5,3").unwrap().follow_up_at, [3.0, 12.5]);
        assert!(options("--wav a.wav --command --follow-up-at 3,x").is_err());
    }

    fn with(line: &str, saved: &str) -> Result<Options, String> {
        read_with(line.split(' ').map(String::from).collect(), || Ok(Some(serde_json::from_str(saved).unwrap())))
    }

    /// What Luna.exe shows as the default is what the engine does without the option.
    #[test]
    fn the_defaults_of_the_settings_are_these() {
        let all = settings::SETTINGS.iter().filter(|(key, _)| *key != "mic");
        let args = all.flat_map(|(key, kind)| match kind.default() {
            Value::Bool(_) => vec![],
            Value::String(s) => vec![format!("--{key}"), s],
            n => vec![format!("--{key}"), n.to_string()],
        });
        let (mut o, d) = (defaults(), defaults());
        assert!(apply(&mut o, args.collect()).unwrap().len() > 20);
        assert_eq!(format!("{:?}", o.params), format!("{:?}", d.params));
        assert_eq!((o.threshold, o.keep, o.stt_model, o.out_dir), (d.threshold, d.keep, d.stt_model, d.out_dir));
        assert!(d.eco && !d.verbose);
        // and every one is an option
        for (key, kind) in &settings::SETTINGS {
            let args = [Some(format!("--{key}")), (!matches!(kind, settings::Kind::Flag(_))).then(|| "1".into())];
            assert!(apply(&mut defaults(), args.into_iter().flatten().collect()).is_ok(), "{key}");
        }
    }

    #[test]
    fn the_command_line_wins_over_the_settings() {
        let saved = r#"{"mic": "7", "threshold": 0.6, "keep": 9, "no-wav": true}"#;
        let o = with("--mic --keep 3", saved).unwrap();
        assert!(matches!(&o.mode, Mode::Mic(Some(capture::Selector::Name(n))) if n == "7"));
        assert!(o.text && o.command && o.out_dir.is_none());
        assert_eq!((o.threshold, o.keep), (0.6, 3));
        assert!(matches!(with("--mic 2", saved).unwrap().mode, Mode::Mic(Some(capture::Selector::Index(2)))));
        assert!(with("--mic --out d", saved).unwrap().out_dir.is_some());
        assert!(!with("--mic", r#"{"text": false}"#).unwrap().text);
        // what is measured with a file does not change with the settings
        for line in ["--wav a.wav", "--protocol", "--mic --no-settings"] {
            assert_eq!(with(line, saved).unwrap().threshold, 0.45, "{line}");
        }
        assert!(with("--mic", r#"{"piece-max-s": 0}"#).err().unwrap().starts_with("settings.json: --piece-max-s"));
    }
}
