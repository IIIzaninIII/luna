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
use crate::llm::Stop;
use crate::tools::day::Day;
use crate::tools::memory::Memory;
use crate::{learn, shortcut, talk, think, tools};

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
            // what it first said, if it only wanted to keep what nobody asked it to
            let first = t.replies.iter().find(|r| !r.calls.is_empty() || !r.text.is_empty()).unwrap_or(&t.replies[0]);
            out["text"] = first.text.as_str().into();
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

/// The day of the conversations.
fn that_day() -> Day {
    Day::new(2026, 9, 2).unwrap()
}

/// What would be kept of a conversation, with nobody asking. In "history", "aside" is what was said with no "ei luna", or was
/// asked of a tool: the model reads it, and it is not to be learned from.
fn learned(case: &Value, model: &Address, tools: &Value, memory: &Memory) -> Value {
    let history = case["history"].as_array().into_iter().flatten();
    let new: Vec<String> = history.filter(|h| h["aside"] != true).filter_map(|h| h["user"].as_str()).map(String::from).collect();
    let (start, today, stop) = (Instant::now(), that_day(), Stop::default());
    let about = memory.about(&new.join(" "));
    let calls = learn::ask(model, tools, &before(case, Some(memory)), &new, about.as_deref(), today, (&stop, 0));
    let mut out = json!({"id": case["id"], "total_s": start.elapsed().as_secs_f64()});
    match calls {
        Ok(calls) => {
            let (keep, ask) = memory.learn(&calls, &new, &new, today);
            let kept = keep.iter().chain(&ask).map(|(f, old)| json!({"text": f.text, "kind": f.kind(), "until": f.until, "replaces": old}));
            (out["kept"], out["calls"]) = (kept.collect(), json!(calls));
        }
        Err(e) => out["error"] = e.into(),
    }
    out
}

pub fn learn(file: &Path, small: bool) -> Result<(), String> {
    let (cases, tools, memory) = (read(file)?, tools::list::all(&apps(), true), full());
    let first = [before(&json!({}), Some(&memory)), vec![talk::user("Oi.")]].concat();
    let server = Server::open(if small { SMALL } else { BEST }, &first, &tools, || false)?.ok_or("it gave up")?;
    cases.iter().try_for_each(|case| send(&learned(case, &server.address, &tools, &memory).to_string()))
}

fn read(file: &Path) -> Result<Vec<Value>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    text.lines().map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", file.display()))).collect()
}

/// `small`: with the model for when there is little memory. `memory`: with as much in the long memory as it always reads.
pub fn run(file: &Path, small: bool, memory: bool) -> Result<(), String> {
    let cases = read(file)?;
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
    fn what_it_learns() {
        use crate::llm::tests::{delta, end, events, server};
        let cases: Vec<Value> =
            include_str!("../brain_bench/learn_cases.jsonl").lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let case = cases.iter().find(|c| c["id"] == "K05").unwrap();
        let old = "Trabalho no Mercado Rio Claro, na padaria";
        let args = json!({"fact": "Trabalho na Livraria Papo", "subject": "user", "kind": "none", "replaces": old});
        let call = json!({"index": 0, "function": {"name": "remember", "arguments": args.to_string()}});
        let (address, asked) = server(vec![events(&[delta(json!({"tool_calls": [call]})), end("tool_calls")])]);
        let out = learned(case, &address, &json!([]), &full());
        assert_eq!(out["kept"], json!([{"text": "Trabalho na Livraria Papo", "kind": "", "until": "", "replaces": old}]));
        assert!(asked.join().unwrap()[0].contains("Hoje é quarta-feira, 2 de setembro de 2026"));
        // what is of the TV is read, and not looked at
        let tv = cases.iter().find(|c| c["id"] == "T01").unwrap();
        let (address, asked) = server(vec![events(&[delta(json!({"content": "Nada."})), end("stop")])]);
        assert_eq!(learned(tv, &address, &json!([]), &full())["kept"], json!([]));
        assert!(!asked.join().unwrap()[0].contains("- Eu moro em Salvador"));
    }

    /// How long the next question waits for the model to start to answer it, after it looked for what to keep or not. It has to
    /// run from beside onnxruntime.dll, or from target/release.
    #[test]
    #[ignore = "opens the model"]
    fn the_next_question() {
        use std::sync::Mutex;
        use std::time::Duration;

        use crate::talk::Talk;
        use crate::tools::{Tools, tests::Fake};
        let list = tools::list::all(&apps(), true);
        let said = "Adotei um cachorro ontem, o nome dele é Vento.";
        let start = || {
            let mut talk = Talk::new("", true);
            for text in ["Quem descobriu a penicilina?", "Me conta uma curiosidade do mar.", said] {
                talk.add(vec![talk::user(text), talk::luna("Que bom! Isso é mesmo muito interessante, e dá uma boa conversa.")]);
            }
            talk.tell(said);
            (Mutex::new(talk), Tools::new(Fake::default(), None, Some(full())))
        };
        let read = |(talk, tools): &(Mutex<Talk>, Tools), more: &str| {
            [talk::with_memory(talk.lock().unwrap().messages(), tools.memory()), vec![talk::user(more)]].concat()
        };
        let never = Stop::default();
        for model in [BEST, SMALL] {
            let server = Server::open(model, &read(&start(), "Oi."), &list, || false).unwrap().unwrap();
            let wait = |messages: &[Value]| {
                let start = Instant::now();
                llm::aside(&server.address, messages, &list, 1, (&never, 0)).map(|_| start.elapsed().as_millis()).unwrap()
            };
            for (how, after) in [("nothing", None), ("all of it", Some(60_000)), ("0.3 s", Some(300)), ("1 s", Some(1000))] {
                let mut times: Vec<u128> = (0..5)
                    .map(|i| {
                        let (both, stop) = (start(), Stop::default());
                        // as after an answer
                        wait(&read(&both, "Oi."));
                        std::thread::scope(|s| {
                            let look = after.map(|_| s.spawn(|| learn::look(&server.address, &list, &both.0, &both.1, &stop, 0).unwrap()));
                            let limit = Instant::now() + Duration::from_millis(after.unwrap_or(0));
                            while look.as_ref().is_some_and(|l| !l.is_finished()) && Instant::now() < limit {
                                std::thread::sleep(Duration::from_millis(5));
                            }
                            stop.stop();
                            wait(&read(&both, &format!("E quantos anos vive um papagaio {i}?")))
                        })
                    })
                    .collect();
                times.sort_unstable();
                println!("{}: after {how}: {times:?} ms", model.name);
            }
        }
    }

    /// What the cases expect can be asked for: score.py would only say that the model got them wrong.
    #[test]
    fn the_expected_calls_exist() {
        let list = tools::list::all(&apps(), true);
        let list = list.as_array().unwrap();
        for file in [include_str!("../brain_bench/cases.jsonl"), include_str!("../brain_bench/memory_cases.jsonl")] {
            for case in file.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()) {
                let expect = case["expect"].as_array().filter(|e| !e.is_empty()).unwrap();
                for call in expect.iter().filter_map(|e| e["calls"].as_array()).flatten() {
                    let tool = list.iter().find(|t| t["function"]["name"] == call[0]);
                    let has = &tool.unwrap_or_else(|| panic!("{}: {}", case["id"], call[0]))["function"]["parameters"]["properties"];
                    for (key, values) in call[1].as_object().unwrap() {
                        assert!(has[key].is_object(), "{}: {key}", case["id"]);
                        let Some(allowed) = has[key]["enum"].as_array() else { continue };
                        let known = |v: &Value| v == "" || v == "*" || allowed.contains(v);
                        assert!(values.as_array().unwrap().iter().all(known), "{}: {key} {values}", case["id"]);
                    }
                }
            }
        }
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
