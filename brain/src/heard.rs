//! What the lines of the engine say: which of them make a command, and whether to trust it.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::llm::Call;
use crate::shortcut::{self, plain};

/// Below this confidence, the text may be wrong.
const UNSURE: f64 = 0.85;

/// With only the first two words, which the instructions explain, "agora abaixa um pouco" was often taken for the TV. Each
/// model has the one that it understood best: with this one, the smaller answered 9 of 27 things that the TV said.
pub const OPEN: &str = "escuta aberta: se continua a conversa ou é um pedido que você atende, é com você. Se é a TV ou outra \
                        pessoa, chame ignore";
/// And with this one, 4 of 27.
pub const OPEN_SMALL: &str = "escuta aberta: ninguém chamou você. Pode ser a TV ou outra pessoa: nesse caso, chame ignore e não \
                              escreva nada. Só responda se a fala continua a conversa ou é um pedido que você atende";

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
        /// With no "ei luna", after an answer: it may be the TV.
        follow_up: bool,
    },
}

impl Heard {
    /// What the model reads: what it has to know, and what was said. `now`: what is going on. `open`: when nobody called.
    pub fn with_notes(&self, now: &[&str], open: &str) -> String {
        let Heard::Ask { text, unsure, lost, follow_up } = self else { return String::new() };
        let open = follow_up.then_some(open);
        let doubt = if *lost { Some("faltou um pedaço") } else { unsure.then_some("transcrição incerta") };
        now.iter().copied().chain(open).chain(doubt).map(|n| format!("[{n}]\n")).collect::<String>() + text
    }

    /// What it clearly asks to play. The names of songs, in any language, are what the engine is most unsure of, and then the
    /// model asks instead of looking. When nobody called and it was well heard, the model is right: "toca a bola" is of the TV.
    pub fn music(&self) -> Option<Call> {
        match self {
            Heard::Ask { text, lost: false, unsure, follow_up } if (*unsure || !follow_up) && !text.contains('?') => {
                shortcut::play(text)
            }
            _ => None,
        }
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
    // how the engine writes it when it did not expect the name
    static CALLED: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^[\s,]*((ei|hey),? (luna|lana)|elana|eluna)\b[\s,.!]*").unwrap());
    let last = &pieces[pieces.len() - 1];
    let whole = last["full_text"].as_str().or(last["text"].as_str()).unwrap_or_default();
    let mut text = NAME.replace_all(whole, " ").trim().to_string();
    if last["called_later"] == true {
        // what came before the name may be the TV: with the name there, it is clear what is for Luna
        let parts: Vec<&str> = NAME.split(whole).map(str::trim).filter(|p| !plain(p).is_empty()).collect();
        text = parts.join(" Ei Luna, ");
    }
    let mut follow_up = last["follow_up"] == true;
    if last["doubtful"] == true || plain(&text).is_empty() {
        return if follow_up { Heard::Ignore } else { Heard::Repeat };
    }
    // said again while the engine was already listening: somebody did call
    if follow_up && CALLED.is_match(whole) {
        let rest = CALLED.replace(&text, "").trim().to_string();
        if plain(&rest).is_empty() {
            return Heard::Ignore;
        }
        (text, follow_up) = (rest, false);
    }
    // the last line has the confidence of the last piece alone
    let confidence = pieces.iter().filter_map(|p| p["confidence"].as_f64()).reduce(f64::min).unwrap_or(0.0);
    Heard::Ask { text, unsure: confidence < UNSURE, lost: last["failed_parts"].as_u64().unwrap_or(0) > 0, follow_up }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(text: &str, unsure: bool, lost: bool) -> Option<Heard> {
        Some(Heard::Ask { text: text.into(), unsure, lost, follow_up: false })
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
    fn called_after_something_else() {
        let line = |text: &str| {
            let line =
                r#"{"transcript": true, "final": true, "part": 1, "called_later": true, "confidence": 0.9, "text": "X"}"#;
            Ear::default().line(&line.replace('X', text))
        };
        let tv = "E agora, o esporte. Ei Luna, que horas são?";
        assert_eq!(line(tv), ask(tv, false, false));
        // with nothing before it, or after it, there is only one thing said
        for (text, clean) in [("Ei, Luna, que horas são?", "que horas são?"), ("Mais um pouco, ei Luna.", "Mais um pouco")] {
            assert_eq!(line(text), ask(clean, false, false));
        }
        assert_eq!(line("Ei Luna."), Some(Heard::Repeat));
    }

    #[test]
    fn called_again_while_it_listens() {
        let line = |text: &str| {
            let line = r#"{"transcript": true, "final": true, "part": 1, "follow_up": true, "confidence": 0.9, "text": "X"}"#;
            Ear::default().line(&line.replace('X', text))
        };
        for text in ["Ei Luna, mais alto.", "Elana, mais alto.", "Ei, Lana. mais alto."] {
            assert_eq!(line(text), ask("mais alto.", false, false), "{text}");
        }
        for text in ["Mais alto, Elana.", "A Elana chegou.", "Luna, mais alto."] {
            assert!(matches!(line(text), Some(Heard::Ask { follow_up: true, .. })), "{text}");
        }
        assert_eq!(line("Elana."), Some(Heard::Ignore));
    }

    #[test]
    fn what_is_music_for_sure() {
        let music = |unsure, lost, follow_up| Heard::Ask { text: "Toca Rio Claro.".into(), unsure, lost, follow_up }.music();
        assert!(
            music(false, false, false).is_some() && music(true, false, false).is_some() && music(true, false, true).is_some()
        );
        assert!(music(false, false, true).is_none() && music(true, true, false).is_none());
    }

    #[test]
    fn what_the_model_reads() {
        let read = |unsure, lost, follow_up, now: &[&str]| {
            Heard::Ask { text: "Oi.".into(), unsure, lost, follow_up }.with_notes(now, OPEN)
        };
        assert_eq!(read(false, false, false, &[]), "Oi.");
        assert_eq!(read(true, false, true, &["agora: x"]), format!("[agora: x]\n[{OPEN}]\n[transcrição incerta]\nOi."));
        assert_eq!(read(true, true, false, &[]), "[faltou um pedaço]\nOi.");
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
        let follow_up = noise.replace("\"part\": 1", "\"part\": 1, \"follow_up\": true");
        assert_eq!(Ear::default().line(&follow_up), Some(Heard::Ignore));
        let clear = follow_up.replace(", \"doubtful\": true", "");
        assert_eq!(
            Ear::default().line(&clear),
            Some(Heard::Ask { text: "Hum.".into(), unsure: true, lost: false, follow_up: true })
        );
        for nothing in [r#""error": "the model gave no text""#, r#""text": "Ei Luna.", "confidence": 0.9"#] {
            let line = format!("{{\"transcript\": true, \"final\": true, \"part\": 1, {nothing}}}");
            assert_eq!(Ear::default().line(&line), Some(Heard::Repeat), "{line}");
        }
    }
}
