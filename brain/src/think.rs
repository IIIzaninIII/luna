//! One command and the model: it asks for tools, the program uses them, and what is said in the end.

use serde_json::Value;

use crate::llm::{Call, Reply};
use crate::talk;
use crate::tools;

/// It may need what came out of a tool to use another one, or to answer.
const STEPS: usize = 3;

#[derive(Debug, Default)]
pub struct Thought {
    /// None: it was not for Luna.
    pub answer: Option<String>,
    /// For the next commands to be understood.
    pub exchange: Vec<Value>,
    /// Each time the model answered.
    pub replies: Vec<Reply>,
}

/// With no emoji, which the model is told not to write and sometimes does: an answer is to be said aloud.
fn spoken(text: &str) -> String {
    let emoji = |c: char| matches!(c, '\u{1F000}'..='\u{1FAFF}' | '\u{2600}'..='\u{27BF}' | '\u{2B00}'..='\u{2BFF}' | '\u{FE0F}' | '\u{200D}');
    text.replace(emoji, " ").split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `before`: the instructions and the conversation. `said`: with the notes, and `text` with none of them.
pub fn think(
    before: Vec<Value>,
    said: &str,
    text: &str,
    ask: &mut dyn FnMut(&[Value]) -> Result<Reply, String>,
    act: &mut dyn FnMut(&Call) -> String,
) -> Result<Thought, String> {
    let mut messages = before;
    messages.push(talk::user(said));
    let mut out = Thought { exchange: vec![talk::user(text)], ..Default::default() };
    let mut done = Vec::new();
    for _ in 0..STEPS {
        let reply = ask(&messages)?;
        let calls = reply.calls.clone();
        let text = spoken(&reply.text);
        out.replies.push(reply);
        if calls.is_empty() {
            if !text.is_empty() {
                done = vec![text];
            }
            break;
        }
        // whatever else it asked for, it said that nobody was talking to Luna
        if calls.iter().any(|c| c.0 == "ignore") {
            return Ok(out);
        }
        let results: Vec<String> = calls.iter().map(&mut *act).collect();
        let turn = talk::called(&calls, &results, &text);
        messages.extend(turn.iter().cloned());
        out.exchange.extend(turn);
        done.extend(results);
        // what the program says is enough, and faster
        if !calls.iter().any(|c| tools::goes_on(&c.0)) {
            break;
        }
    }
    if done.is_empty() {
        return Err("no text and no tool".into());
    }
    let answer = done.join(" ");
    out.exchange.push(talk::luna(&answer));
    out.answer = Some(answer);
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
        let out = think(vec![talk::user("antes")], "[nota]\nOi.", "Oi.", &mut ask, &mut |c| format!("{}.", c.0));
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
    fn what_is_done_needs_no_second_time() {
        let (asked, out) = run(vec![calls(&[("volume", json!({"action": "up"})), ("open_app", json!({}))])]);
        let out = out.unwrap();
        assert_eq!((asked, out.answer.as_deref(), out.exchange.len()), (1, Some("volume. open_app."), 5));
    }

    #[test]
    fn what_was_looked_up_goes_back_to_the_model() {
        let look = || calls(&[("datetime", json!({"what": "date"})), ("volume", json!({"action": "up"}))]);
        let (asked, out) = run(vec![look(), says("Faltam 3 dias.")]);
        assert_eq!((asked, out.unwrap().answer.as_deref()), (2, Some("Faltam 3 dias.")));
        // with nothing to say in the end, what was done is said
        assert_eq!(run(vec![look(), says("")]).1.unwrap().answer.as_deref(), Some("datetime. volume."));
        let (asked, out) = run(vec![look(), look(), look(), look()]);
        assert!(asked == STEPS && out.unwrap().answer.unwrap().ends_with("volume."));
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
