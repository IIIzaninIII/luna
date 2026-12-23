//! luna_stt — writes what was said in the commands luna_vad cuts.
//!
//!   luna_stt --wav a.wav b.wav     one JSON line per file
//!   luna_stt --events              reads the JSON lines of luna_vad / luna_engine --comando on stdin and writes
//!                                  them again, with the text in each one that has a "wav"

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use luna_stt::{Options, Pieces, RATE, Stt, Transcript, names, wav};
use serde_json::{Map, Value, json};

const MODEL: &str = "cohere-2b-int8";

const HELP: &str = "\
usage: luna_stt (--wav FILE.wav... | --events) [options]
  --wav FILE...     mono int16 WAV, 16 kHz; one JSON line per file, with \"erro\" if it fails: the others go on, and
                    the exit code is 1
  --events          JSON lines of luna_vad or luna_engine --comando on stdin; each one goes out again, and those
                    with a \"wav\" gain \"texto\", \"confianca\", \"stt_ms\" and, when they apply, \"duvidoso\"
                    (probably noise, or cut in a loop) and \"nomes\" (what the list of names changed). The last piece
                    of a long speech brings all of them together in \"texto_completo\": there, \"duvidoso\" means
                    that no piece was clear, and \"partes_com_erro\" how many are missing or were cut in a loop
                    In a pipe or a file, accents come as \\u00e9, the same text to any reader of JSON
  --model DIR       folder of the model, or its name in models/ (default cohere-2b-int8; cohere-nano-int8
                    is three times faster, with twice the errors)
  --names FILE      names the text may have, one per line, in UTF-8 (default nomes.txt next to the exe or in
                    this repository, if there is one)
  --name-margin N   how much less likely than the original the text with the name may be (default 6)
  --threads N       default 4
  --ort DLL         onnxruntime.dll (default: ORT_DYLIB_PATH, the exe folder, then this repository)
  --version         writes the version and ends";

const VERSION: &str = concat!("luna_stt ", env!("CARGO_PKG_VERSION"));

/// `eprintln!`, except that it does not end the program if nobody reads stderr anymore.
macro_rules! note {
    ($($text:tt)*) => {{
        let _ = std::io::Write::write_all(&mut std::io::stderr(), format!("{}\n", format_args!($($text)*)).as_bytes());
    }};
}

struct Arguments {
    wavs: Vec<PathBuf>,
    events: bool,
    model: PathBuf,
    ort: Option<PathBuf>,
    options: Options,
}

fn main() {
    if let Err(e) = run() {
        note!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let a = arguments()?;
    let dll = ort_path(a.ort)?;
    let env = ort::init_from(&dll)
        .map_err(|e| format!("load {}: {e}", dll.display()))?
        .with_name("luna_stt")
        .with_telemetry(false) // on by default in the DLL for Windows
        .build()
        .map_err(|e| format!("create ORT environment: {e}"))?;
    let start = Instant::now();
    let mut stt = Stt::open(&env, &model_folder(&a.model), a.options)?;
    note!("ready in {:.1} s", start.elapsed().as_secs_f64());
    let failed = files(&a.wavs, |file| listen(&mut stt, file), send)?;
    if a.events {
        events(std::io::stdin().lock().split(b'\n'), |file| listen(&mut stt, file), send)?;
    }
    if failed > 0 { Err(format!("{failed} of {} files failed (see \"erro\")", a.wavs.len())) } else { Ok(()) }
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
                send(HELP)?;
                std::process::exit(0);
            }
            "--version" => {
                send(VERSION)?;
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{HELP}")),
        }
    }
    if o.wavs.is_empty() && !o.events {
        return Err(HELP.into());
    }
    if let Some(file) = names_file {
        o.options.names = names::read_file(&file)?;
    }
    Ok(o)
}

// ---------------------------------------------------------------- files

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))
}

/// Repository root when running from stt/target/<profile>/luna_stt.exe.
fn repo_dir() -> Option<PathBuf> {
    exe_dir().and_then(|d| d.ancestors().nth(3).map(Path::to_path_buf))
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
    near(&format!("models/{name}")).unwrap_or(model.to_path_buf())
}

/// A whole path to a file that exists: for a bare name Windows also looks in System32, where there may be another version.
fn ort_path(given: Option<PathBuf>) -> Result<PathBuf, String> {
    let dll = match given.or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from)) {
        Some(dll) if dll.is_file() => dll,
        // a relative path may also be from the exe folder
        Some(dll) => near(&dll.to_string_lossy())
            .ok_or_else(|| format!("{}: no such file (--ort or ORT_DYLIB_PATH)", dll.display()))?,
        None => near("onnxruntime.dll")
            .ok_or("onnxruntime.dll is not next to luna_stt.exe nor in the repository: run install.ps1, or use --ort DLL")?,
    };
    std::path::absolute(&dll).map_err(|e| format!("{}: {e}", dll.display()))
}

// ---------------------------------------------------------------- transcription

/// Transcribes the file; also returns how long it took, in ms.
fn listen(stt: &mut Stt, file: &Path) -> Result<(Transcript, f64), String> {
    let (audio, rate) = wav::read(file)?;
    if rate as usize != RATE {
        return Err(format!("{}: expected 16 kHz, found {rate} Hz", file.display()));
    }
    let start = Instant::now();
    let t = stt.transcribe(&audio)?;
    Ok((t, start.elapsed().as_secs_f64() * 1e3))
}

/// Adds the result to the line.
fn fill(line: &mut Map<String, Value>, t: &Transcript, doubtful: bool, ms: f64) {
    line.insert("texto".into(), json!(t.text));
    line.insert("confianca".into(), json!((f64::from(t.confidence) * 1e3).round() / 1e3));
    if doubtful {
        line.insert("duvidoso".into(), json!(true));
    }
    if !t.renamed.is_empty() {
        let changes: Vec<Value> =
            t.renamed.iter().map(|r| json!({"de": r.from, "para": r.to, "ganho": (f64::from(r.gain) * 10.0).round() / 10.0})).collect();
        line.insert("nomes".into(), json!(changes));
    }
    line.insert("stt_ms".into(), json!(ms.round()));
}

/// One line per file, with "erro" in those that could not be read or transcribed; returns how many these are.
fn files(
    wavs: &[PathBuf],
    mut listen: impl FnMut(&Path) -> Result<(Transcript, f64), String>,
    mut send: impl FnMut(&str) -> Result<(), String>,
) -> Result<usize, String> {
    let mut failed = 0;
    for file in wavs {
        let mut line = Map::from_iter([("wav".to_string(), json!(file.to_string_lossy()))]);
        match listen(file) {
            Ok((t, ms)) => fill(&mut line, &t, t.doubtful(), ms),
            Err(e) => {
                line.insert("erro".into(), json!(e));
                failed += 1;
            }
        }
        send(&written(line))?;
    }
    Ok(failed)
}

fn events(
    lines: impl Iterator<Item = std::io::Result<Vec<u8>>>,
    mut listen: impl FnMut(&Path) -> Result<(Transcript, f64), String>,
    mut send: impl FnMut(&str) -> Result<(), String>,
) -> Result<(), String> {
    let mut pieces = Pieces::default();
    for line in lines {
        let line = line.map_err(|e| format!("stdin: {e}"))?;
        // a byte that is not UTF-8 only spoils its own line
        let line = String::from_utf8_lossy(line.strip_suffix(b"\r").unwrap_or(&line));
        let line = line.trim_start_matches('\u{feff}'); // PowerShell may start the pipe with a BOM
        // what is not an event (a log line) goes through as it came
        let Ok(Value::Object(mut event)) = serde_json::from_str::<Value>(line) else {
            send(line)?;
            continue;
        };
        let part = event.get("parte").and_then(Value::as_u64);
        if part == Some(1) {
            pieces = Pieces::default(); // the command before it may have had no end
        }
        let last = event.contains_key("comando");
        let long = last && part > Some(1);
        if let Some(file) = event.get("wav").and_then(Value::as_str).map(PathBuf::from) {
            // one unreadable file must not stop the assistant
            match listen(&file) {
                Ok((t, ms)) => {
                    pieces.add(&t);
                    fill(&mut event, &t, t.doubtful() && !long, ms);
                }
                Err(e) => {
                    event.insert("erro".into(), json!(e));
                }
            }
        }
        // luna_vad and luna_engine also say here that a WAV could not be written
        pieces.failed += usize::from(event.contains_key("erro"));
        if long {
            event.insert("texto_completo".into(), json!(pieces.text()));
            if pieces.doubtful() {
                event.insert("duvidoso".into(), json!(true));
            }
            if pieces.failed > 0 {
                event.insert("partes_com_erro".into(), json!(pieces.failed));
            }
        }
        if last {
            pieces = Pieces::default();
        }
        send(&written(event))?;
    }
    Ok(())
}

/// The line as text. Windows PowerShell 5.1 reads a pipe in another encoding than UTF-8 and spoils the accents, so only a
/// console gets them as they are.
fn written(line: Map<String, Value>) -> String {
    let line = Value::Object(line).to_string();
    if std::io::stdout().is_terminal() { line } else { ascii(&line) }
}

/// The same JSON with `\u00e9` for "é": outside its strings JSON is ASCII already.
fn ascii(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    for c in json.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            out.extend(c.encode_utf16(&mut [0; 2]).iter().map(|unit| format!("\\u{unit:04x}")));
        }
    }
    out
}

fn send(line: &str) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}").and_then(|_| out.flush()).map_err(|e| format!("stdout: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every WAV says its own name; "noise" is unclear, and "gone" cannot be read.
    fn fake(file: &Path) -> Result<(Transcript, f64), String> {
        let name = file.to_str().unwrap();
        let confidence = if name == "noise" { 0.3 } else { 0.9 };
        let heard = Transcript { text: name.into(), confidence, ..Default::default() };
        if name == "gone" { Err(name.into()) } else { Ok((heard, 1.0)) }
    }

    /// What comes out for these lines.
    fn heard(lines: &[&str]) -> Vec<Value> {
        heard_bytes(&lines.iter().map(|line| line.as_bytes()).collect::<Vec<_>>())
    }

    fn heard_bytes(lines: &[&[u8]]) -> Vec<Value> {
        let mut out = Vec::new();
        let lines = lines.iter().map(|line| Ok(line.to_vec()));
        let send = |line: &str| {
            out.push(serde_json::from_str(line).unwrap_or(json!(line)));
            Ok(())
        };
        events(lines, fake, send).unwrap();
        out
    }

    #[test]
    fn a_missing_dll_is_not_looked_for_in_system32() {
        let gone = ort_path(Some("kernel32.dll".into())).unwrap_err(); // Windows would find this one
        assert!(gone.contains("no such file"), "{gone}");
        assert!(ort_path(Some("Cargo.toml".into())).unwrap().is_absolute());
    }

    #[test]
    fn the_last_line_of_a_long_speech_speaks_for_all_of_it() {
        let out = heard(&[
            r#"{"parcial": true, "parte": 1, "wav": "given up"}"#,
            r#"{"comando": true, "motivo": "novo_gatilho"}"#,
            r#"{"parcial": true, "parte": 1, "wav": "no end"}"#,
            r#"{"parcial": true, "parte": 1, "wav": "once"}"#,
            r#"{"parcial": true, "parte": 2, "wav": "gone"}"#,
            r#"{"parcial": true, "parte": 3, "wav": null, "erro": "disk full"}"#,
            r#"{"comando": true, "parte": 4, "wav": "noise"}"#,
            r#"{"comando": true, "parte": 1, "wav": "noise"}"#,
        ]);
        assert_eq!(out[1], json!({"comando": true, "motivo": "novo_gatilho"}));
        assert_eq!(out[4], json!({"parcial": true, "parte": 2, "wav": "gone", "erro": "gone"}));
        // "noise" alone would be doubtful, but there was a clear piece before it
        let last = json!({"comando": true, "parte": 4, "wav": "noise", "texto": "noise", "confianca": 0.3, "stt_ms": 1.0,
            "texto_completo": "once noise", "partes_com_erro": 2});
        assert_eq!(out[6], last);
        // and the next command starts from nothing
        let next = json!({"comando": true, "parte": 1, "wav": "noise", "texto": "noise", "confianca": 0.3, "stt_ms": 1.0,
            "duvidoso": true});
        assert_eq!(out[7], next);
    }

    #[test]
    fn a_long_speech_with_no_clear_piece_is_doubtful() {
        let out = heard(&[
            r#"{"parcial": true, "parte": 1, "wav": "noise"}"#,
            r#"{"comando": true, "parte": 2, "wav": "gone"}"#,
        ]);
        assert_eq!(out[0]["duvidoso"], json!(true));
        let last = json!({"comando": true, "parte": 2, "wav": "gone", "erro": "gone",
            "texto_completo": "noise", "duvidoso": true, "partes_com_erro": 1});
        assert_eq!(out[1], last);
    }

    #[test]
    fn a_byte_that_is_not_utf8_does_not_end_the_program() {
        let out = heard_bytes(&[b"{\"wav\": \"\xe1\"}\r", b"\xff", b"\xef\xbb\xbf{\"wav\": \"next\"}"]);
        assert_eq!((&out[0]["texto"], &out[1], &out[2]["texto"]), (&json!("\u{fffd}"), &json!("\u{fffd}"), &json!("next")));
    }

    #[test]
    fn a_file_that_fails_does_not_stop_the_others() {
        let mut out = Vec::new();
        let send = |line: &str| {
            out.push(serde_json::from_str::<Value>(line).unwrap());
            Ok(())
        };
        assert_eq!(files(&["gone".into(), "once".into()], fake, send), Ok(1));
        assert_eq!((&out[0], &out[1]["texto"]), (&json!({"wav": "gone", "erro": "gone"}), &json!("once")));
    }

    #[test]
    fn accents_survive_any_encoding_of_the_pipe() {
        let line = json!({"wav": "C:\\vídeos\\a.wav", "texto": "são 3 €, \u{1f600}\n"});
        let out = ascii(&line.to_string());
        assert!(out.is_ascii() && out.contains(r"v\u00eddeos\\a.wav") && out.contains(r"\ud83d\ude00"), "{out}");
        assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), line);
    }

    #[test]
    fn what_is_not_an_event_goes_through_as_it_came() {
        let lines = ["ready", "", "[1, 2]", r#"{"gatilho_s":1.0}"#];
        assert_eq!(heard(&lines), [json!("ready"), json!(""), json!([1, 2]), json!({"gatilho_s": 1.0})]);
    }
}
