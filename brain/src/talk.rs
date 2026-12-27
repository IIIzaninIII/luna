//! What was said lately, as the model reads it: it is what makes "mais um pouco" mean something. Only in memory, and only
//! while the conversation goes on.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::{Value, json};

use crate::llm::Call;
use crate::persona::instructions;
use crate::shortcut::{self, plain};

/// After this long with nothing said, it is another conversation.
const OVER: Duration = Duration::from_secs(10 * 60);
/// About 1700 tokens, of the 8 thousand that the model has for everything: the instructions, the tools and the names of the
/// programs take more than 4, a full memory up to 1.1, and what it thinks up to 1.
const MOST: usize = 6_000;

/// How many of what the user told it keeps.
const TOLD: usize = 12;

pub fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

pub fn luna(text: &str) -> Value {
    json!({"role": "assistant", "content": text})
}

/// The calls of the model and what it may read of what came out of each.
pub fn called(calls: &[Call], results: &[&str], text: &str) -> Vec<Value> {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    // 9 letters or digits: some models want exactly that
    let ids: Vec<String> = calls.iter().map(|_| format!("call{:05}", NEXT.fetch_add(1, Relaxed) % 100_000)).collect();
    let asked: Vec<Value> = std::iter::zip(&ids, calls)
        .map(|(id, (name, args))| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args.to_string()}}))
        .collect();
    let mut out = vec![json!({"role": "assistant", "content": text, "tool_calls": asked})];
    out.extend(
        ids.iter()
            .zip(calls)
            .zip(results)
            .map(|((id, (name, _)), result)| json!({"role": "tool", "tool_call_id": id, "name": name, "content": result})),
    );
    out
}

/// The instructions, what is always known, and the conversation. The memory is not in the instructions because the tools come
/// after them, and all of it would be read again at each new fact.
pub fn with_memory(mut messages: Vec<Value>, memory: Option<String>) -> Vec<Value> {
    if let Some(memory) = memory {
        messages.splice(1..1, [user(&memory), luna("Certo.")]);
    }
    messages
}

/// What the user said, the last one first.
pub fn said(messages: &[Value]) -> Vec<String> {
    messages.iter().rev().filter(|m| m["role"] == "user").filter_map(|m| m["content"].as_str()).map(String::from).collect()
}

/// Whether the last thing that Luna said was that she would keep what she was told: "Se você me disser, eu guardo". What comes
/// right after it is the answer, even with no "ei luna", and so is what comes after she asked what it was. When she wants a
/// "pode guardar", only that will do.
pub fn offered(messages: &[Value]) -> bool {
    static OFFER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\b(guardo|guarde|guardar|anoto|anotar)\b").unwrap());
    let last = messages.last().filter(|m| m["role"] == "assistant").and_then(|m| m["content"].as_str()).unwrap_or_default();
    let asked = || last.trim_end().ends_with('?') && said(messages).first().is_some_and(|t| shortcut::asks_to_keep(t));
    // "vou guardar isso" waits for nothing
    let will = plain(last).contains("vou guardar") || plain(last).contains("vou anotar");
    !last.contains("\"pode guardar\"") && !will && (OFFER.is_match(last) || asked())
}

pub struct Talk {
    instructions: String,
    /// What was said, what was done and what was answered, each time.
    exchanges: Vec<Vec<Value>>,
    last: Option<Instant>,
    /// What the user told Luna, clearly and by calling her, and whether she already looked for what to remember in it.
    told: Vec<(String, bool)>,
}

impl Default for Talk {
    fn default() -> Talk {
        Talk::new("", false)
    }
}

impl Talk {
    pub fn new(persona: &str, memory: bool) -> Talk {
        Talk { instructions: instructions(persona, memory), exchanges: Vec::new(), last: None, told: Vec::new() }
    }

    /// The instructions and the conversation until now.
    pub fn messages(&mut self) -> Vec<Value> {
        if self.last.is_some_and(|t| t.elapsed() > OVER) {
            self.clear();
        }
        let first = json!({"role": "system", "content": self.instructions});
        std::iter::once(first).chain(self.exchanges.iter().flatten().cloned()).collect()
    }

    pub fn clear(&mut self) {
        self.exchanges.clear();
        self.told.clear();
    }

    pub fn tell(&mut self, text: &str) {
        self.told.push((text.into(), false));
        let old = self.told.len().saturating_sub(TOLD);
        self.told.drain(..old);
    }

    /// All of it, or only what is new, the first one first.
    pub fn told(&self, all: bool) -> Vec<String> {
        self.told.iter().filter(|t| all || !t.1).map(|t| t.0.clone()).collect()
    }

    /// What was new when it looked, and no more than that.
    pub fn looked(&mut self, new: &[String]) {
        self.told.iter_mut().filter(|t| new.contains(&t.0)).for_each(|t| t.1 = true);
    }

    pub fn add(&mut self, exchange: Vec<Value>) {
        self.exchanges.push(exchange);
        self.last = Some(Instant::now());
        let sizes: Vec<usize> = self.exchanges.iter().map(|e| e.iter().map(|m| m.to_string().len()).sum()).collect();
        let mut total: usize = sizes.iter().sum();
        if total > MOST {
            // half at once, and not a little each time: what comes after what is taken out has to be read again
            let old = sizes.iter().take_while(|size| (total > MOST / 2).then(|| total -= **size).is_some()).count();
            self.exchanges.drain(..old);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_she_offers_to_keep() {
        let last = |text: &str| offered(&[user("Eu sabe onde eu moro?"), luna(text)]);
        assert!(last("Não, isso não está na memória. Se você me disser, eu guardo.") && last("Não sei. Quer que eu guarde?"));
        assert!(offered(&[user("Lembra de uma coisa pra mim."), luna("Claro, o que é?")]) && !last("Não sei. Onde é?"));
        assert!(!last("Muito tempo mesmo. Vou guardar isso."));
        assert!(!last("Guardei: \"Moro em Rio Claro\".") && !last("Não sei onde você mora.") && !offered(&[]));
        assert!(!last("Guardo \"Moro em Rio Claro\"? Para confirmar, diga \"pode guardar\"."));
    }

    #[test]
    fn a_call_and_what_came_out_of_it() {
        let calls = [("volume".into(), json!({"action": "up"})), ("datetime".into(), json!({}))];
        let out = called(&calls, &["Volume em 40%.", "sexta-feira"], "");
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["tool_calls"][0]["function"], json!({"name": "volume", "arguments": "{\"action\":\"up\"}"}));
        for i in 0..2 {
            assert_eq!(out[0]["tool_calls"][i]["id"], out[i + 1]["tool_call_id"]);
        }
        assert!(out[1]["tool_call_id"] != out[2]["tool_call_id"] && out[1]["tool_call_id"].as_str().unwrap().len() == 9);
    }

    #[test]
    fn the_oldest_is_forgotten() {
        let mut talk = Talk::default();
        assert_eq!(talk.messages().len(), 1);
        for i in 0..100 {
            talk.add(vec![user(&format!("{i} {}", "a".repeat(500))), luna("Tá.")]);
            let size: usize = talk.messages()[1..].iter().map(|m| m.to_string().len()).sum();
            assert!(size <= MOST, "{size}");
        }
        let messages = talk.messages();
        assert!(messages.len() > 10 && messages[0]["role"] == "system" && messages[1]["role"] == "user");
        assert!(messages[messages.len() - 2]["content"].as_str().unwrap().starts_with("99 "));
        // one that is too long alone goes too
        talk.add(vec![user(&"a".repeat(2 * MOST))]);
        assert_eq!(talk.messages().len(), 1);
        talk.add(vec![user("Oi.")]);
        assert_eq!(talk.messages().len(), 2);
        // a computer that has just started has no such time
        if let Some(before) = Instant::now().checked_sub(OVER + Duration::from_secs(1)) {
            talk.last = Some(before);
            assert_eq!(talk.messages().len(), 1);
        }
    }
}
