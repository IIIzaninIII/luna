//! luna_stt — writes what was said in the commands luna_vad cuts.
//!
//!   luna_stt --wav a.wav b.wav     one JSON line per file
//!   luna_stt --events              reads the JSON lines of luna_vad / luna_engine --comando on stdin and writes
//!                                  them again, with the text in each one that has a "wav"

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use luna_stt::{Options, RATE, Stt, Transcript, names, wav};
use serde_json::{Map, Value, json};

const MODEL: &str = "cohere-2b-int8";
/// Where ONNX Runtime usually is, relative to the folder that holds this repository.
const ORT_VENVS: [&str; 2] = [
    "luna-stt/stt_bench/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll",
    "livekit-wakeword/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll",
];

const HELP: &str = "\
usage: luna_stt (--wav FILE.wav... | --events) [options]
  --wav FILE...     mono int16 WAV, 16 kHz; one JSON line per file
  --events          JSON lines of luna_vad or luna_engine --comando on stdin; each one goes out again, and those
                    with a \"wav\" gain \"texto\", \"confianca\", \"stt_ms\" and, when they apply, \"duvidoso\"
                    (probably noise), \"nomes\" (what the list of names changed) and \"texto_completo\" (the
                    last piece of a long speech: all pieces together)
  --model DIR       folder of the model, or its name in models/ (default cohere-2b-int8; cohere-nano-int8
                    is three times faster, with twice the errors)
  --names FILE      names the text may have, one per line (default nomes.txt next to the exe or in this
                    repository, if there is one)
  --name-margin N   how much less likely than the original the text with the name may be (default 6)
  --threads N       default 4
  --ort DLL         onnxruntime.dll (default: ORT_DYLIB_PATH, the exe folder, then the venvs of stt_bench and
                    livekit-wakeword)";

struct Arguments {
    wavs: Vec<PathBuf>,
    events: bool,
    model: PathBuf,
    ort: Option<PathBuf>,
    options: Options,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let a = arguments()?;
    let dll = ort_path(a.ort);
    let env = ort::init_from(&dll)
        .map_err(|e| format!("load {}: {e}", dll.display()))?
        .with_name("luna_stt")
        .build()
        .map_err(|e| format!("create ORT environment: {e}"))?;
    let start = Instant::now();
    let mut stt = Stt::open(&env, &model_folder(&a.model), a.options)?;
    eprintln!("ready in {:.1} s", start.elapsed().as_secs_f64());
    for file in &a.wavs {
        let mut line = Map::from_iter([("wav".to_string(), json!(file.to_string_lossy()))]);
        listen(&mut stt, file, &mut line)?;
        send(&Value::Object(line).to_string())?;
    }
    if a.events { events(&mut stt) } else { Ok(()) }
}

fn arguments() -> Result<Arguments, String> {
    let mut o = Arguments { wavs: Vec::new(), events: false, model: MODEL.into(), ort: None, options: Options::default() };
    let mut names_file = near("nomes.txt");
    let mut args = std::env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--wav" => {
                while let Some(file) = args.next_if(|a| !a.starts_with("--")) {
                    o.wavs.push(file.into());
                }
            }
            "--events" => o.events = true,
            "--model" => o.model = value()?.into(),
            "--names" => names_file = Some(value()?.into()),
            "--name-margin" => o.options.name_margin = value()?.parse().map_err(|_| "--name-margin must be a number")?,
            "--threads" => o.options.threads = value()?.parse().map_err(|_| "--threads must be a whole number")?,
            "--ort" => o.ort = Some(value()?.into()),
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{HELP}")),
        }
    }
    if o.wavs.is_empty() && !o.events {
        return Err(HELP.into());
    }
    if let Some(file) = names_file {
        o.options.names = names::read_list(&std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?);
    }
    Ok(o)
}

// ---------------------------------------------------------------- files

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))
}

/// Repository root when running from target/<profile>/luna_stt.exe.
fn repo_dir() -> Option<PathBuf> {
    exe_dir().and_then(|d| d.ancestors().nth(2).map(Path::to_path_buf))
}

/// A file next to the exe or in the repository, if it exists.
fn near(rel: &str) -> Option<PathBuf> {
    [exe_dir(), repo_dir()].into_iter().flatten().map(|d| d.join(rel)).find(|p| p.exists())
}

fn model_folder(model: &Path) -> PathBuf {
    if model.is_dir() {
        return model.to_path_buf();
    }
    let name = model.to_string_lossy();
    near(&format!("models/{name}")).or_else(|| near(&format!("stt_bench/models/{name}"))).unwrap_or(model.to_path_buf())
}

fn ort_path(given: Option<PathBuf>) -> PathBuf {
    let beside = || repo_dir().and_then(|r| r.parent().map(Path::to_path_buf));
    given
        .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from))
        .or_else(|| near("onnxruntime.dll"))
        .or_else(|| ORT_VENVS.iter().filter_map(|v| Some(beside()?.join(v))).find(|p| p.exists()))
        .unwrap_or("onnxruntime.dll".into())
}

// ---------------------------------------------------------------- transcription

/// Transcribes the file and adds the result to the line.
fn listen(stt: &mut Stt, file: &Path, line: &mut Map<String, Value>) -> Result<Transcript, String> {
    let (audio, rate) = wav::read(file)?;
    if rate as usize != RATE {
        return Err(format!("{}: expected 16 kHz, found {rate} Hz", file.display()));
    }
    let start = Instant::now();
    let t = stt.transcribe(&audio)?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    line.insert("texto".into(), json!(t.text));
    line.insert("confianca".into(), json!((f64::from(t.confidence) * 1e3).round() / 1e3));
    if t.doubtful() {
        line.insert("duvidoso".into(), json!(true));
    }
    if !t.renamed.is_empty() {
        let changes: Vec<Value> =
            t.renamed.iter().map(|r| json!({"de": r.from, "para": r.to, "ganho": (f64::from(r.gain) * 10.0).round() / 10.0})).collect();
        line.insert("nomes".into(), json!(changes));
    }
    line.insert("stt_ms".into(), json!(ms.round()));
    Ok(t)
}

fn events(stt: &mut Stt) -> Result<(), String> {
    let mut pieces: Vec<String> = Vec::new();
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| format!("stdin: {e}"))?;
        // what is not an event (a log line) goes through as it came
        let Ok(Value::Object(mut event)) = serde_json::from_str::<Value>(&line) else {
            send(&line)?;
            continue;
        };
        if let Some(file) = event.get("wav").and_then(Value::as_str).map(PathBuf::from) {
            // one unreadable file must not stop the assistant
            match listen(stt, &file, &mut event) {
                Ok(t) => pieces.extend((!t.text.is_empty()).then_some(t.text)),
                Err(e) => {
                    event.insert("erro".into(), json!(e));
                }
            }
        }
        if event.contains_key("comando") {
            if event.get("parte").and_then(Value::as_u64).unwrap_or(1) > 1 {
                event.insert("texto_completo".into(), json!(pieces.join(" ")));
            }
            pieces.clear();
        }
        send(&Value::Object(event).to_string())?;
    }
    Ok(())
}

fn send(line: &str) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}").and_then(|_| out.flush()).map_err(|e| format!("stdout: {e}"))
}
