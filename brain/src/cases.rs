//! --cases: what the brain does with the cases of `brain_bench/`, one line for each, for `score.py` to read. The tools do
//! nothing, and answer what they answered to the models that were compared.

use std::path::Path;
use std::time::Instant;

use luna_common::llms::{BEST, SMALL};
use luna_common::send;
use serde_json::{Value, json};

use crate::heard::{Ear, Heard};
use crate::llm::{self, Address, Call};
use crate::persona::instructions;
use crate::server::{Server, open_ear};
use crate::tools::memory::Memory;
use crate::{shortcut, talk, think, tools};

/// The programs of the cases.
const APPS: [&str; 12] = [
    "Bloco de Notas", "Calculadora", "Chrome", "Configurações", "E-mail", "Excel", "Explorador de Arquivos", "PowerPoint",
    "Spotify", "Steam", "Word", "YouTube",
];

/// Among as many others as a computer has: names that everybody knows, and games that do not exist.
fn apps() -> Vec<&'static str> {
    let mut out: Vec<&str> = include_str!("../brain_bench/apps.txt").lines().chain(APPS).collect();
    out.sort_by_key(|n| shortcut::plain(n));
    out
}

/// What somebody who does not exist told Luna.
fn full() -> Memory {
    Memory::invented(include_str!("../brain_bench/memory.txt"))
}

fn result(call: &Call) -> String {
    match call.0.as_str() {
        "datetime" if call.1["date"].as_str().unwrap_or_default().is_empty() => {
            return format!("quarta-feira, 2 de setembro, 14:10. {}", tools::NO_SUMS);
        }
        "datetime" => "quarta-feira, 2 de setembro, 14:10",
        "list_reminders" => "1. timer, faltam 12 minutos",
        "media" => "ok. Tocando: Aquarela do Bairro",
        "remember" => "Guardei.",
        "forget" => "Esqueci.",
        "close_app" | "power" => "esperando a confirmação do usuário",
        _ => "ok",
    }
    .into()
}

/// The instructions, and what was said and done before.
fn before(case: &Value, memory: Option<&Memory>) -> Vec<Value> {
    let mut out = vec![json!({"role": "system", "content": instructions("", memory.is_some())})];
    for item in case["history"].as_array().into_iter().flatten() {
        if let Some(text) = item["user"].as_str() {
            out.push(talk::user(text));
        } else if let Some(text) = item["luna"].as_str() {
            out.push(talk::luna(text));
        } else {
            let call = (item["call"][0].as_str().unwrap_or_default().to_string(), item["call"][1].clone());
            out.extend(talk::called(&[call], &[item["result"].as_str().unwrap_or_default()], ""));
        }
    }
    talk::with_memory(out, memory.and_then(Memory::always))
}

fn answer(case: &Value, model: &Address, open: &str, tools: &Value, memory: Option<&Memory>) -> Value {
    let mut ear = Ear::default();
    let mut lines = case["lines"].as_array().cloned().unwrap_or_default();
    if let (Some(last), true) = (lines.last_mut(), case["follow_up"] == true) {
        last["follow_up"] = true.into();
    }
    let heard = lines.iter().filter_map(|l| ear.line(&l.to_string())).next_back();
    let act = match &heard {
        None => "drop",
        Some(Heard::Repeat) => "repeat",
        Some(Heard::Ignore) => "ignore",
        Some(Heard::Ask { .. }) => "ask",
    };
    let mut out = json!({"id": case["id"], "act": act, "heard": "", "sure": true});
    let Some(heard @ Heard::Ask { text, unsure, lost, follow_up }) = &heard else { return out };
    out["heard"] = text.as_str().into();
    out["sure"] = (!unsure && !lost).into();
    let known = shortcut::find(text).or_else(|| follow_up.then(|| shortcut::after(&before(case, None), text))?);
    let known = known.or_else(|| shortcut::memory(text).filter(|c| memory.is_some() && c.1["which"] != "last"));
    if let Some(call) = known.filter(|_| !lost && !(*unsure && *follow_up)) {
        out["turns"] = json!([[call]]);
        (out["decide_s"], out["shortcut"]) = (0.0.into(), true.into());
        return out;
    }
    let now = case["now"].as_str().map(|now| format!("agora: {now}"));
    let about = memory.and_then(|m| m.about(text));
    let notes: Vec<&str> = now.as_deref().into_iter().chain(about.as_deref()).collect();
    let (start, mut decided) = (Instant::now(), None);
    let mut ask = |messages: &[Value]| {
        let reply = llm::chat(model, messages, tools);
        decided.get_or_insert(start.elapsed().as_secs_f64());
        reply
    };
    let mut act = |call: &Call| match memory {
        Some(m) if call.0 == "recall" => m.recall(call.1["about"].as_str().unwrap_or_default()),
        _ => result(call),
    };
    let thought = think::think(before(case, memory), &heard.with_notes(&notes, open), text, heard.music(), &mut ask, &mut act);
    out["decide_s"] = decided.into();
    match thought {
        Ok(t) => {
            out["helped"] = t.helped.into();
            out["turns"] = t.replies.iter().map(|r| json!(r.calls)).collect();
            out["text"] = t.replies[0].text.as_str().into();
            out["last_text"] = t.replies[t.replies.len() - 1].text.as_str().into();
            out["finish"] = if t.replies.iter().any(|r| r.cut) { "length" } else { "stop" }.into();
            out["tokens"] = t.replies.iter().map(|r| r.tokens).sum::<u64>().into();
            out["total_s"] = start.elapsed().as_secs_f64().into();
            if let Some(e) = t.failed {
                (out["failed"], out["last_text"]) = (e.into(), t.answer.into());
            }
        }
        Err(e) => out["error"] = e.into(),
    }
    out
}

/// `small`: with the model for when there is little memory. `memory`: with as much in the long memory as it always reads.
pub fn run(file: &Path, small: bool, memory: bool) -> Result<(), String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let cases = text.lines().map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", file.display())));
    let cases: Vec<Value> = cases.collect::<Result<_, _>>()?;
    let tools = tools::list::all(&apps(), memory);
    let memory = memory.then(full);
    let memory = memory.as_ref();
    let first = [before(&json!({}), memory), vec![talk::user("Oi.")]].concat();
    let model = if small { SMALL } else { BEST };
    let server = Server::open(model, &first, &tools, || false)?.ok_or("it gave up")?;
    cases.iter().try_for_each(|case| send(&answer(case, &server.address, open_ear(model), &tools, memory).to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heard::OPEN;

    #[test]
    fn a_case_with_everything() {
        let case = json!({
            "history": [{"user": "Conta vinte minutos."}, {"call": ["timer", {"minutes": 20}], "result": "ok"}, {"luna": "Prontinho."}],
            "id": "X", "now": "tocando música", "follow_up": true,
            "lines": [{"transcript": true, "final": true, "part": 1, "text": "Muda pra dez.", "confidence": 0.8}],
        });
        use crate::llm::tests::{delta, end, events, server};
        let call = |name: &str| events(&[delta(json!({"tool_calls": [{"index": 0, "function": {"name": name, "arguments": "{}"}}]})), end("tool_calls")]);
        let (address, asked) = server(vec![call("cancel_reminder"), call("timer")]);
        let out = answer(&case, &address, OPEN, &tools::list::all(&APPS, false), None);
        assert_eq!(out["turns"], json!([[["cancel_reminder", {}]], [["timer", {}]]]));
        assert_eq!((&out["act"], &out["sure"], &out["finish"]), (&json!("ask"), &json!(false), &json!("stop")));
        let asked = asked.join().unwrap();
        assert!(asked[0].contains("chame ignore]\\n[transcrição incerta]\\nMuda pra dez."));
        assert!(asked[0].contains("Prontinho.") && asked[1].contains("cancel_reminder"));
    }

    #[test]
    fn a_full_memory() {
        let memory = full();
        let always = memory.always().unwrap();
        // it is measured with all that it may have, and with what does not fit
        assert!(always.contains("Há mais") && always.contains("Sensível") && always.len() > 1500, "{always}");
        let case = json!({
            "id": "X", "lines": [{"transcript": true, "final": true, "part": 1, "text": "Posso comer amendoim?", "confidence": 0.9}],
        });
        use crate::llm::tests::{delta, end, events, server};
        let call = |name: &str, args: &str| events(&[delta(json!({"tool_calls": [{"index": 0, "function": {"name": name, "arguments": args}}]})), end("tool_calls")]);
        let (address, asked) = server(vec![call("recall", "{\"about\": \"saúde\"}"), call("ignore", "{}")]);
        answer(&case, &address, OPEN, &tools::list::all(&APPS, true), Some(&memory));
        let asked = asked.join().unwrap();
        assert!(asked[0].contains("[memória]\\n- ") && asked[0].contains("[memória: Tenho alergia a amendoim]\\nPosso"));
        assert!(asked[1].matches("alergia a amendoim").count() == 2 && asked[0].contains("\"remember\""));
    }

    #[test]
    fn a_remark_about_the_volume() {
        let mut case = json!({
            "history": [{"user": "Volume em trinta."}, {"call": ["volume", {"percent": 30}], "result": "ok"}, {"luna": "Volume em 30%."}],
            "follow_up": true,
            "lines": [{"transcript": true, "final": true, "part": 1, "text": "Tá muito alto.", "confidence": 0.9}],
        });
        let (address, asked) = crate::llm::tests::server(vec![]);
        let out = answer(&case, &address, OPEN, &json!([]), None);
        assert_eq!((&out["turns"], &out["shortcut"]), (&json!([[["volume", {"action": "down"}]]]), &json!(true)));
        // whoever says "ei luna" may mean something else, and has the model
        case["follow_up"] = false.into();
        assert_eq!(answer(&case, &address, OPEN, &json!([]), None)["shortcut"], Value::Null);
        drop(asked);
    }
}
