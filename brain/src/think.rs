//! One command and the model: it asks for tools, the program uses them, and what is said in the end.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::llm::{Call, Reply};
use crate::shortcut;
use crate::talk;
use crate::tools;

/// It may need what came out of a tool to use another one, or to answer.
const STEPS: usize = 3;

/// What comes out of "remember" when the user only told something.
const ONLY_TOLD: &str = "Ele só contou, não pediu para guardar. Responda ao que ele disse, como em uma conversa, em uma frase curta, \
                         sem falar em guardar nem em memória.";
/// If the model has nothing to say about it.
const HEARD: &str = "Entendi.";

#[derive(Debug, Default)]
pub struct Thought {
    /// None: it was not for Luna.
    pub answer: Option<String>,
    /// For the next commands to be understood.
    pub exchange: Vec<Value>,
    /// Each time the model answered.
    pub replies: Vec<Reply>,
    /// Why it did not answer after using a tool: what came out of it is said as it is.
    pub failed: Option<String>,
    /// It only talked, and `clear` was done.
    pub helped: bool,
}

/// With no emoji, which the model is told not to write and sometimes does: an answer is to be said aloud.
pub fn spoken(text: &str) -> String {
    let emoji = |c: char| matches!(c, '\u{1F000}'..='\u{1FAFF}' | '\u{2600}'..='\u{27BF}' | '\u{2B00}'..='\u{2BFF}' | '\u{FE0F}' | '\u{200D}');
    text.replace(emoji, " ").split_whitespace().collect::<Vec<_>>().join(" ")
}

/// "Anotado. Sem carne, então.": without what says that it was kept or will be, since it was not yet and may never be. An
/// offer stays: "se você me disser, eu guardo".
fn not_kept(text: &str) -> String {
    static KEPT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)[^.!?]*\b(anotad[oa]|anotei|guardei|registrad[oa]|registrei|vou (guardar|anotar|registrar|me lembrar|lembrar))\b[^.!?]*[.!?]*\s*").unwrap()
    });
    let left = KEPT.replace_all(text, "").trim().to_string();
    if left.is_empty() { HEARD.into() } else { left }
}

/// `before`: the instructions and the conversation. `said`: with the notes, and `text` with none of them. `clear`: what to do
/// if the model only talks about it.
pub fn think(
    before: Vec<Value>,
    said: &str,
    text: &str,
    mut clear: Option<Call>,
    ask: &mut dyn FnMut(&[Value]) -> Result<Reply, String>,
    act: &mut dyn FnMut(&Call) -> String,
) -> Result<Thought, String> {
    let to_keep = shortcut::asks_to_keep(text) || talk::offered(&before);
    // "o nome não está anotado" may be the answer to a question
    let question = text.contains('?');
    let mut told = false;
    let mut messages = before;
    messages.push(talk::user(said));
    let mut out = Thought { exchange: vec![talk::user(text)], ..Default::default() };
    // what to say, and what the model may read of it later
    let mut done: Vec<(String, String)> = Vec::new();
    for _ in 0..STEPS {
        let mut reply = match ask(&messages) {
            Ok(reply) => reply,
            Err(e) if told || !done.is_empty() => {
                out.failed = Some(e);
                break;
            }
            Err(e) => return Err(e),
        };
        // "não conheço essa música": it did not look for it
        if let Some(call) = clear.take().filter(|_| reply.calls.is_empty()) {
            (reply.calls, reply.text, out.helped) = (vec![call], String::new(), true);
        }
        if !to_keep && reply.calls.iter().any(|c| c.0 == "remember") {
            let all = reply.calls.clone();
            reply.calls.retain(|c| c.0 != "remember");
            if reply.calls.is_empty() && reply.text.trim().is_empty() {
                // it is not in the exchange: nothing was done, and it is looked at when the conversation stops
                let last = messages.len();
                messages.extend(talk::called(&all, &vec![ONLY_TOLD; all.len()], ""));
                if !reply.reasoning.is_empty() {
                    messages[last]["reasoning_content"] = reply.reasoning.as_str().into();
                }
                told = true;
                out.replies.push(reply);
                continue;
            }
        }
        for call in &mut reply.calls {
            shortcut::for_spotify_to_know(text, call);
            shortcut::right_volume(text, call);
            shortcut::right_memory(text, call);
        }
        let (calls, reasoning) = (reply.calls.clone(), reply.reasoning.clone());
        let text = spoken(&reply.text);
        let text = if !to_keep && (told || !question) && calls.is_empty() && out.replies.iter().all(|r| r.calls.is_empty()) && !text.is_empty() { not_kept(&text) } else { text };
        out.replies.push(reply);
        if calls.is_empty() {
            if !text.is_empty() {
                done = vec![(text.clone(), text)];
            }
            break;
        }
        // whatever else it asked for, it said that nobody was talking to Luna
        if calls.iter().any(|c| c.0 == "ignore") {
            return Ok(out);
        }
        let results: Vec<String> = calls.iter().map(&mut *act).collect();
        let read: Vec<&str> = calls.iter().zip(&results).map(|(c, r)| tools::kept(&c.0, r)).collect();
        let turn = talk::called(&calls, &read, &text);
        let last = messages.len();
        messages.extend(turn.iter().cloned());
        // it goes on from what it was thinking, and only until it answers
        if !reasoning.is_empty() {
            messages[last]["reasoning_content"] = reasoning.into();
        }
        out.exchange.extend(turn);
        done.extend(results.iter().zip(read).map(|(said, read)| (tools::plain_result(said), tools::plain_result(read))));
        // what the program says is enough, and faster. And of what it may not read, the model says that it does not know
        let hidden = done.iter().any(|(said, read)| said != read);
        if hidden || !calls.iter().any(|c| tools::goes_on(&c.0)) || results.iter().any(|r| tools::is_question(r)) {
            break;
        }
    }
    if done.is_empty() && told {
        done = vec![(HEARD.into(), HEARD.into())];
    }
    if done.is_empty() {
        return Err("no text and no tool".into());
    }
    // of the questions, the last one has all of what they were about. It comes after what was done
    if let Some(i) = done.iter().rposition(|d| tools::is_question(&d.0)) {
        let question = done.remove(i);
        done.retain(|d| !tools::is_question(&d.0));
        done.push(question);
    }
    let (said, read): (Vec<String>, Vec<String>) = done.into_iter().unzip();
    out.exchange.push(talk::luna(&read.join(" ")));
    out.answer = Some(said.join(" "));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn says(text: &str) -> Reply {
        Reply { text: text.into(), ..Default::default() }
    }

    fn calls(calls: &[(&str, Value)]) -> Reply {
        Reply { calls: calls.iter().map(|(n, a)| (n.to_string(), a.clone())).collect(), ..Default::default() }
    }

    /// With a model that gives these replies, and tools that say their names: how many times it was asked, and the end.
    fn run(replies: Vec<Reply>) -> (usize, Result<Thought, String>) {
        let (mut left, mut sizes) = (replies.into_iter(), Vec::new());
        let mut ask = |messages: &[Value]| {
            sizes.push(messages.len());
            left.next().ok_or("asked again".to_string())
        };
        let out = think(vec![talk::user("antes")], "[nota]\nOi.", "Oi.", None, &mut ask, &mut |c| format!("{}.", c.0));
        assert!(sizes.is_sorted() && sizes[0] == 2);
        (sizes.len(), out)
    }

    #[test]
    fn only_talk() {
        let (asked, out) = run(vec![says("Oi!")]);
        let out = out.unwrap();
        assert_eq!((asked, out.answer.as_deref()), (1, Some("Oi!")));
        assert_eq!(out.exchange, [talk::user("Oi."), talk::luna("Oi!")]);
        assert!(run(vec![says("")]).1.is_err());
    }

    #[test]
    fn who_only_tells_gets_an_answer() {
        let keep = || calls(&[("remember", json!({"fact": "Moro em Rio Claro"}))]);
        let run = |said: &str, replies: Vec<Reply>| {
            let mut left = replies.into_iter();
            let mut ask = |_: &[Value]| left.next().ok_or("asked again".to_string());
            think(vec![], said, said, None, &mut ask, &mut |c| format!("{}.", c.0)).unwrap()
        };
        let said = "Eu moro em Rio Claro.";
        let out = run(said, vec![keep(), says("Que lugar bonito!")]);
        assert_eq!(out.answer.as_deref(), Some("Que lugar bonito!"));
        // as if it had never been called: it is still to be looked at
        assert_eq!(out.exchange, [talk::user(said), talk::luna("Que lugar bonito!")]);
        assert!(out.replies.iter().all(|r| r.calls.is_empty()));
        for (says_so, right) in [
            ("Anotado, Beto. Sem carne então.", "Sem carne então."),
            ("Certo, anotado: 3 de abril de 1990.", HEARD),
            ("Entendido, eu anotei aqui.", HEARD),
            ("Que legal, Beto! Bem-vindo, Vento.", "Que legal, Beto! Bem-vindo, Vento."),
        ] {
            assert_eq!(run(said, vec![keep(), says(says_so)]).answer.as_deref(), Some(right));
        }
        let direct = |text: &str| run(said, vec![says(text)]).answer.unwrap();
        assert_eq!(direct("Muito tempo mesmo. Vou guardar isso."), "Muito tempo mesmo.");
        for stays in ["Não sei. Se você me disser, eu guardo.", "Quer que eu guarde isso?"] {
            assert_eq!(direct(stays), stays);
        }
        let answer = "O nome não está anotado.";
        assert_eq!(run("Que remédio eu tomo?", vec![says(answer)]).answer.as_deref(), Some(answer));
        // it insists, it stops answering, it had already answered, and it did something else too
        assert_eq!(run(said, vec![keep(), keep(), keep()]).answer.as_deref(), Some(HEARD));
        assert_eq!(run(said, vec![keep()]).answer.as_deref(), Some(HEARD));
        assert_eq!(run(said, vec![Reply { text: "Que bom!".into(), ..keep() }]).answer.as_deref(), Some("Que bom!"));
        let both = calls(&[("remember", json!({})), ("volume", json!({"action": "up"}))]);
        assert_eq!(run(said, vec![both]).answer.as_deref(), Some("Volume."));
        assert_eq!(run("Lembra que eu moro em Rio Claro.", vec![keep()]).answer.as_deref(), Some("Remember."));
    }

    #[test]
    fn what_is_clear_is_done_anyway() {
        let play = || Some(("play_music".to_string(), json!({"query": "Vento Inventado"})));
        let run = |reply: Reply| {
            let mut reply = Some(reply);
            let mut ask = |_: &[Value]| reply.take().ok_or("asked again".to_string());
            think(vec![], "Toca Vento Inventado.", "Toca Vento Inventado.", play(), &mut ask, &mut |c| format!("{}.", c.0))
                .unwrap()
        };
        let out = run(says("Não conheço essa. De quem é?"));
        assert_eq!((out.answer.as_deref(), out.helped), (Some("Play_music."), true));
        assert!(!json!(out.exchange).to_string().contains("conheço"));
        // what the model does is better, and it may be the TV
        let out = run(calls(&[("media", json!({"action": "next"}))]));
        assert_eq!((out.answer.as_deref(), out.helped), (Some("Media."), false));
        assert_eq!(run(calls(&[("ignore", json!({}))])).answer, None);
    }

    #[test]
    fn what_is_done_needs_no_second_time() {
        let (asked, out) = run(vec![calls(&[("volume", json!({"action": "up"})), ("open_app", json!({}))])]);
        let out = out.unwrap();
        assert_eq!((asked, out.answer.as_deref(), out.exchange.len()), (1, Some("Volume. Open_app."), 5));
    }

    #[test]
    fn what_was_looked_up_goes_back_to_the_model() {
        let look = || calls(&[("datetime", json!({"what": "date"})), ("volume", json!({"action": "up"}))]);
        let (asked, out) = run(vec![look(), says("Faltam 3 dias.")]);
        assert_eq!((asked, out.unwrap().answer.as_deref()), (2, Some("Faltam 3 dias.")));
        // with nothing to say in the end, what was done is said
        assert_eq!(run(vec![look(), says("")]).1.unwrap().answer.as_deref(), Some("Datetime. Volume."));
        // nor when it stops answering: nothing is done again
        let (asked, out) = run(vec![look()]);
        let out = out.unwrap();
        assert_eq!((asked, out.answer.as_deref(), out.failed.as_deref()), (2, Some("Datetime. Volume."), Some("asked again")));
        assert_eq!(run(vec![]).1.unwrap_err(), "asked again");
        let (asked, out) = run(vec![look(), look(), look(), look()]);
        assert!(asked == STEPS && out.unwrap().answer.unwrap().ends_with("Volume."));
    }

    #[test]
    fn it_has_no_say_in_what_it_may_not_read() {
        let (asked, out) =
            run(vec![calls(&[("datetime", json!({"what": "time"})), ("media", json!({"action": "info"}))]), says("Não sei.")]);
        let out = out.unwrap();
        assert_eq!((asked, out.answer.as_deref()), (1, Some("Datetime. Media.")));
        assert!(!json!(out.exchange).to_string().contains("edia."));
    }

    #[test]
    fn it_goes_on_from_what_it_was_thinking() {
        let look = Reply { reasoning: "Que horas são?".into(), ..calls(&[("datetime", json!({}))]) };
        let (mut left, mut seen) = (vec![look, says("São 14h.")].into_iter(), Vec::new());
        let mut ask = |messages: &[Value]| {
            seen = messages.to_vec();
            left.next().ok_or(String::new())
        };
        let out = think(vec![], "Horas?", "Horas?", None, &mut ask, &mut |_| "14:00".into()).unwrap();
        assert_eq!((&seen[1]["reasoning_content"], &seen[2]["role"]), (&json!("Que horas são?"), &json!("tool")));
        assert!(out.exchange.len() == 4 && out.exchange.iter().all(|m| m.get("reasoning_content").is_none()));
    }

    #[test]
    fn no_emoji() {
        for (written, said) in [
            ("De nada! 😊", "De nada!"),
            ("Boa ❤️ sorte 👨‍👩‍👧\namanhã.", "Boa sorte amanhã."),
            ("5 × 3 = 15, a 30 °C: \"olá\" — ありがとう", "5 × 3 = 15, a 30 °C: \"olá\" — ありがとう"),
        ] {
            assert_eq!(run(vec![says(written)]).1.unwrap().answer.as_deref(), Some(said));
        }
        // nothing but an emoji is no answer
        assert!(run(vec![says("👍")]).1.is_err());
    }

    #[test]
    fn not_for_luna() {
        let (_, out) = run(vec![calls(&[("volume", json!({"action": "up"})), ("ignore", json!({}))])]);
        assert!(out.unwrap().answer.is_none());
    }
}
