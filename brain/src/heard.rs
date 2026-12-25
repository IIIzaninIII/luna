//! What the lines of the engine say: which of them make a command, and whether to trust it.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::shortcut::plain;

/// Below this confidence, the text may be wrong.
const UNSURE: f64 = 0.85;

#[derive(Debug, PartialEq)]
pub enum Heard {
    /// Something was said to Luna, and it is not clear what.
    Repeat,
    /// Noise, with nobody having called Luna.
    Ignore,
    Ask {
        text: String,
        unsure: bool,
        /// A piece of it could not be written.
        lost: bool,
    },
}

impl Heard {
    /// What the model reads: what it has to know, and what was said. `now`: what is going on.
    pub fn with_notes(&self, now: &[&str]) -> String {
        let Heard::Ask { text, unsure, lost } = self else { return String::new() };
        let doubt = if *lost { Some("faltou um pedaço") } else { unsure.then_some("transcrição incerta") };
        now.iter().copied().chain(doubt).map(|n| format!("[{n}]\n")).collect::<String>() + text
    }
}

/// Keeps the pieces of a long speech until the last one: half a command is not a command.
#[derive(Default)]
pub struct Ear {
    pieces: Vec<Value>,
}

impl Ear {
    /// A line of the engine, and the command that ends in it.
    pub fn line(&mut self, line: &str) -> Option<Heard> {
        let v: Value = serde_json::from_str(line).ok()?;
        if v["transcript"] != true {
            return None;
        }
        // the one before it never ended
        if v["part"] == 1 {
            self.pieces.clear();
        }
        let last = v["final"] == true;
        self.pieces.push(v);
        last.then(|| hear(&std::mem::take(&mut self.pieces)))
    }
}

/// The pieces of a command, with the last one.
fn hear(pieces: &[Value]) -> Heard {
    // said again in the middle of a command, it is not part of it
    static NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[\s,]*\bei,? luna\b[\s,]*").unwrap());
    let last = &pieces[pieces.len() - 1];
    let whole = last["full_text"].as_str().or(last["text"].as_str()).unwrap_or_default();
    let text = NAME.replace_all(whole, " ").trim().to_string();
    if last["doubtful"] == true || plain(&text).is_empty() {
        return if last["follow_up"] == true { Heard::Ignore } else { Heard::Repeat };
    }
    // the last line has the confidence of the last piece alone
    let confidence = pieces.iter().filter_map(|p| p["confidence"].as_f64()).reduce(f64::min).unwrap_or(0.0);
    Heard::Ask { text, unsure: confidence < UNSURE, lost: last["failed_parts"].as_u64().unwrap_or(0) > 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(text: &str, unsure: bool, lost: bool) -> Option<Heard> {
        Some(Heard::Ask { text: text.into(), unsure, lost })
    }

    #[test]
    fn a_command_in_pieces() {
        let mut ear = Ear::default();
        assert_eq!(ear.line(r#"{"det": true, "pos": 1, "score": 0.5}"#), None);
        assert_eq!(ear.line("not json"), None);
        assert_eq!(ear.line(r#"{"transcript": true, "final": false, "part": 1, "text": "Abre,", "confidence": 0.6}"#), None);
        assert_eq!(ear.line(r#"{"transcript": true, "final": false, "part": 2, "error": "x"}"#), None);
        let last = r#"{"transcript": true, "final": true, "part": 3, "text": "o Word.", "confidence": 0.9,
            "full_text": "Abre, ei luna, o Word.", "failed_parts": 1}"#;
        assert_eq!(ear.line(last), ask("Abre o Word.", true, true));
        let one = r#"{"transcript": true, "final": true, "part": 1, "text": "Mais alto.", "confidence": 0.85}"#;
        assert_eq!(ear.line(one), ask("Mais alto.", false, false));
    }

    #[test]
    fn what_the_model_reads() {
        let read = |unsure, lost, now: &[&str]| Heard::Ask { text: "Oi.".into(), unsure, lost }.with_notes(now);
        assert_eq!(read(false, false, &[]), "Oi.");
        assert_eq!(read(true, false, &["escuta aberta"]), "[escuta aberta]\n[transcrição incerta]\nOi.");
        assert_eq!(read(true, true, &[]), "[faltou um pedaço]\nOi.");
    }

    #[test]
    fn a_command_that_never_ended_is_not_in_the_next() {
        let mut ear = Ear::default();
        ear.line(r#"{"transcript": true, "final": false, "part": 1, "text": "Apaga", "confidence": 0.2}"#);
        let next = r#"{"transcript": true, "final": true, "part": 1, "text": "Mais alto.", "confidence": 0.9}"#;
        assert_eq!(ear.line(next), ask("Mais alto.", false, false));
    }

    #[test]
    fn noise_and_nothing() {
        let noise = r#"{"transcript": true, "final": true, "part": 1, "text": "Hum.", "confidence": 0.3, "doubtful": true}"#;
        assert_eq!(Ear::default().line(noise), Some(Heard::Repeat));
        assert_eq!(Ear::default().line(&noise.replace("true}", "true, \"follow_up\": true}")), Some(Heard::Ignore));
        for nothing in [r#""error": "the model gave no text""#, r#""text": "Ei Luna.", "confidence": 0.9"#] {
            let line = format!("{{\"transcript\": true, \"final\": true, \"part\": 1, {nothing}}}");
            assert_eq!(Ear::default().line(&line), Some(Heard::Repeat), "{line}");
        }
    }
}
