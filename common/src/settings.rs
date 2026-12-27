//! settings.json: what `Luna` writes, and `luna_engine --mic` and `luna_brain` read. Each key of the engine is the name of
//! an option of it, without the `--`; one that is not there has its default.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::files::{decode, home};

pub enum Kind {
    Flag(bool),
    Text(&'static str),
    /// The default, and the least, the most and the step that the window offers.
    Number(f64, f64, f64, f64),
    /// Milliseconds with commas between them, or "none".
    List(&'static str),
    /// The default, and all that there are.
    Choice(&'static str, &'static [&'static str]),
}
use Kind::*;

/// The defaults are the engine's (a test there compares them), except for `text`, which is on.
pub const SETTINGS: [(&str, Kind); 28] = [
    ("mic", Text("")), // part of the name; empty is the Windows default
    ("text", Flag(true)), // off: --command
    ("stt-model", Text("cohere-2b-int8")),
    ("threshold", Number(0.45, 0.05, 0.95, 0.01)),
    ("wait-s", Number(4.0, 1.0, 30.0, 0.5)),
    ("long-silence-ms", Number(2000.0, 300.0, 10000.0, 100.0)),
    ("story-silence-ms", Number(3000.0, 500.0, 15000.0, 100.0)),
    ("far-db", Number(12.0, 0.0, 40.0, 1.0)),
    ("far-s", Number(5.0, 0.0, 60.0, 0.5)),
    ("out", Text("commands")),
    ("no-wav", Flag(false)), // after "out", which would turn it off
    ("keep", Number(50.0, 1.0, 1000.0, 1.0)),
    ("turn-threshold", Number(0.95, 0.05, 1.0, 0.01)),
    ("pause-ms", Number(250.0, 100.0, 3000.0, 10.0)),
    ("reask-ms", List("500")),
    ("story-after-s", Number(6.0, 0.0, 60.0, 0.5)),
    ("story-pause-ms", Number(1000.0, 100.0, 10000.0, 50.0)),
    ("story-reask-ms", List("1500")),
    ("piece-s", Number(15.0, 5.0, 25.0, 1.0)),
    ("piece-max-s", Number(25.0, 5.0, 35.0, 1.0)),
    ("max-s", Number(0.0, 0.0, 3600.0, 10.0)),
    ("min-speech-ms", Number(100.0, 0.0, 1000.0, 10.0)),
    ("min-command-ms", Number(450.0, 0.0, 3000.0, 10.0)),
    ("pre-pad-ms", Number(300.0, 0.0, 1000.0, 10.0)),
    ("turn-pre-ms", Number(100.0, 0.0, 1000.0, 10.0)),
    ("vad-threshold", Number(0.5, 0.05, 0.95, 0.01)),
    ("no-eco", Flag(false)),
    ("verbose", Flag(false)),
];

/// Those that are not of the engine: of the brain, and of what the window downloads.
pub const BRAIN: [(&str, Kind); 17] = [
    ("persona", Choice("warm", &["warm", "playful", "brief", "formal"])),
    ("llm", Text(AUTO)), // or a name of llms.rs, or the path of one of the next
    ("llm-files", Text("")), // the models that the user added, with | between them
    ("llm-memory-gb", Number(14.0, 1.0, 64.0, 1.0)),
    ("llm-idle-min", Number(15.0, 0.0, 240.0, 5.0)), // 0: never closes by itself
    ("download-mbps", Number(0.0, 0.0, 10000.0, 5.0)), // 0: no limit
    ("memory", Flag(true)),
    // what to do with each kind of thing that the user tells
    ("memory-password", Choice("never", MAY_KEEP)),
    ("memory-document", Choice("never", MAY_KEEP)),
    ("memory-bank", Choice("never", MAY_KEEP)),
    ("memory-health", Choice("mark", MAY_KEEP)),
    ("memory-money", Choice("mark", MAY_KEEP)),
    ("memory-address", Choice("mark", MAY_KEEP)),
    ("memory-others", Choice("mark", MAY_KEEP)),
    ("memory-blocked", Text("")), // words of the user, with | between them: what has one of them is never kept
    ("memory-alone", Flag(true)), // what matters of a conversation too, and not only what was asked for
    ("memory-follow-up", Flag(false)), // also what is said with no "ei luna", which may be of the TV
];
/// Never, only after asking, marked as sensitive, or as anything else.
const MAY_KEEP: &[&str] = &["never", "ask", "mark", "keep"];
/// The best model, or the small one when there is not enough memory for it.
pub const AUTO: &str = "auto";

pub fn all() -> impl Iterator<Item = &'static (&'static str, Kind)> {
    SETTINGS.iter().chain(&BRAIN)
}

/// A setting of the file, or its default.
pub fn value(map: &Map<String, Value>, key: &str) -> Value {
    map.get(key).cloned().or_else(|| Some(all().find(|(k, _)| *k == key)?.1.default())).unwrap_or_default()
}

impl Kind {
    pub fn default(&self) -> Value {
        match *self {
            Flag(on) => on.into(),
            Text(s) | List(s) | Choice(s, _) => s.into(),
            Number(n, ..) => number(n),
        }
    }

    /// The value in its usual form (2000.0 is 2000), or what it should be.
    fn read(&self, v: &Value) -> Result<Value, &'static str> {
        match self {
            Flag(_) => v.as_bool().map(Value::from).ok_or("true or false"),
            Text(_) => v.as_str().map(Value::from).ok_or("a text"),
            Number(..) => v.as_f64().filter(|n| *n >= 0.0).map(number).ok_or("a number, 0 or more"),
            Choice(_, all) => v.as_str().filter(|s| all.contains(s)).map(Value::from).ok_or("one of those that Luna.exe shows"),
            List(_) => v.as_str().filter(|s| is_list(s)).map(Value::from).ok_or("numbers with commas between them, or \"none\""),
        }
    }
}

pub fn number(n: f64) -> Value {
    if n.fract() == 0.0 && n.abs() < 1e15 { (n as i64).into() } else { n.into() }
}

pub fn is_list(s: &str) -> bool {
    s == "none" || s.split(',').all(|x| x.trim().parse::<u32>().is_ok())
}

/// The file, there or not: in the folder of the release package, or at the root of the repository.
pub fn path() -> PathBuf {
    home().join("settings.json")
}

/// The settings in the file, or none if there is no file.
pub fn read(file: &Path) -> Result<Option<Map<String, Value>>, String> {
    let bytes = match std::fs::read(file) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        r => r.map_err(|e| format!("read {}: {e}", file.display()))?,
    };
    parse(&decode(&bytes)).map(Some).map_err(|e| format!("{}: {e}", file.display()))
}

fn parse(text: &str) -> Result<Map<String, Value>, String> {
    let mut map: Map<String, Value> = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())?;
    for (key, kind) in all() {
        if let Some(v) = map.get_mut(*key) {
            *v = kind.read(v).map_err(|what| format!("\"{key}\" should be {what}"))?;
        }
    }
    Ok(map)
}

/// Whole or not at all: the engine may be opening.
pub fn write(file: &Path, text: &str) -> Result<(), String> {
    let new = file.with_extension("new");
    let done = std::fs::write(&new, text).and_then(|_| std::fs::rename(&new, file));
    done.map_err(|e| format!("write {}: {e}", file.display()))
}

/// The options of the engine that say the same, but for the microphone, and the keys that are none of them.
pub fn options(map: &Map<String, Value>) -> (Vec<String>, Vec<&str>) {
    let mut args = Vec::new();
    for (key, kind) in SETTINGS.iter().filter(|(key, _)| *key != "mic") {
        let default = kind.default();
        let v = map.get(*key).unwrap_or(&default);
        match v {
            Value::Bool(on) if *key == "text" => args.push(if *on { "--text" } else { "--command" }.into()),
            Value::Bool(true) => args.push(format!("--{key}")),
            Value::Bool(false) => {}
            v if *v == default => {}
            Value::String(s) => args.extend([format!("--{key}"), s.clone()]),
            v => args.extend([format!("--{key}"), v.to_string()]),
        }
    }
    let unknown = map.keys().map(String::as_str).filter(|k| !all().any(|(key, _)| key == k));
    (args, unknown.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_becomes_options() {
        let map = parse("\u{feff}{\"mic\": \"A50\", \"keep\": 9.0, \"far-db\": 12, \"no-wav\": true, \"out\": \"d\", \"x\": 1}").unwrap();
        let (args, unknown) = options(&map);
        assert_eq!(args, ["--text", "--out", "d", "--no-wav", "--keep", "9"]);
        assert_eq!(unknown, ["x"]);
        // the engine has nothing to do with those of the brain, and says nothing
        let brain = parse("{\"persona\": \"brief\", \"llm-idle-min\": 0}").unwrap();
        assert_eq!(options(&brain), (vec!["--text".into()], vec![]));
        assert_eq!((value(&brain, "persona"), value(&brain, "llm")), ("brief".into(), AUTO.into()));
        assert_eq!(options(&parse("{\"text\": false, \"threshold\": 0.5}").unwrap()).0, ["--command", "--threshold", "0.5"]);
    }

    #[test]
    fn a_wrong_value_says_which() {
        for (text, key) in [("{\"keep\": \"9\"}", "keep"), ("{\"text\": 1}", "text"), ("{\"persona\": \"x\"}", "persona"), ("{\"reask-ms\": \"5,a\"}", "reask-ms")] {
            assert!(parse(text).unwrap_err().contains(key), "{text}");
        }
        assert!(parse("[]").is_err() && parse("{").is_err() && parse("{\"far-s\": -1}").is_err());
    }

    #[test]
    fn written_and_read() {
        let file = std::env::temp_dir().join(format!("luna_settings_{}.json", std::process::id()));
        assert_eq!(read(&file), Ok(None));
        write(&file, "{\"mic\": \"é\"}").unwrap();
        assert_eq!(read(&file).unwrap().unwrap()["mic"], "é");
        std::fs::remove_file(&file).unwrap();
    }
}
