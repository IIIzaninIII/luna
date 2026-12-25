//! luna_brain — opens `luna_engine`, which listens, and a language model; understands what was said, does it and answers.
//!
//!   luna_brain                              the microphone, as in `luna_engine --mic --text`
//!   luna_brain [the options of luna_engine] the same, with them (without --text there is nothing to understand)
//!   luna_brain --cases FILE                 the cases of brain_bench, with tools that do nothing (see cases.rs)
//!   luna_brain --version
//!
//! The lines of the engine go on to stdout as they came, with those of the brain among them:
//!   {"answer": true, "text": "São 14h32."}
//!   {"thinking": true}     the model has something to answer; false: it was nothing to answer
//!   {"model": "loading"}   and then "ready", or "failed"; "missing" if it is not installed
//! In stderr are the messages of both, which never have what was said.

mod cases;
mod heard;
mod llm;
mod persona;
mod server;
mod shortcut;
mod talk;
mod think;
mod tools;

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use luna_common::{json, note, process, send};

use heard::{Ear, Heard};
use llm::{Address, Call};
use server::Server;
use talk::Talk;

const REPEAT: &str = "Não entendi. Pode repetir?";
const LOST: &str = "Perdi um pedaço do que você disse. Pode repetir?";
const UNKNOWN: &str = "Isso eu ainda não sei fazer.";
const NO_MODEL: &str = "Agora só consigo o básico, porque o modelo de linguagem não abriu.";
const STUCK: &str = "Não consegui pensar nisso agora. Pode tentar de novo?";

/// Does it, and what to say. The log has which tool it was, and never what was said.
fn act(call: &Call, how: fn(&Call) -> Result<String, String>) -> String {
    let start = Instant::now();
    let result = how(call);
    let end = result.as_ref().err().map(|e| format!(" failed: {e}")).unwrap_or_default();
    note!("{} {}{end} ({} ms)", process::now(), call.0, start.elapsed().as_millis());
    result.unwrap_or_else(|_| tools::failed(&call.0).into())
}

#[derive(Debug, PartialEq)]
enum Next {
    Say(String),
    Nothing,
    /// Only the model knows.
    Think,
}

/// What needs no model.
fn settle(heard: &Heard, talk: &Mutex<Talk>) -> Next {
    let text = match heard {
        Heard::Ignore => return Next::Nothing,
        Heard::Repeat => return Next::Say(REPEAT.into()),
        // what is missing could change all of it
        Heard::Ask { lost: true, .. } => return Next::Think,
        Heard::Ask { text, .. } => text,
    };
    if shortcut::about(text) {
        talk.lock().unwrap().add(vec![talk::user(text), talk::luna(tools::ABOUT)]);
        return Next::Say(tools::ABOUT.into());
    }
    // `unsure` stops nothing here: a whole sentence of the shortcut is hardly a mistake, and all it does can be undone
    let Some(call) = shortcut::find(text) else { return Next::Think };
    let said = act(&call, tools::call);
    let mut exchange = vec![talk::user(text)];
    exchange.extend(talk::called(&[call], std::slice::from_ref(&said), ""));
    exchange.push(talk::luna(&said));
    talk.lock().unwrap().add(exchange);
    Next::Say(said)
}

/// What the model says to it, or None if it was not for Luna.
fn ask(model: &Address, tools: &serde_json::Value, heard: &Heard, talk: &Mutex<Talk>) -> Option<String> {
    let Heard::Ask { text, .. } = heard else { return None };
    let start = Instant::now();
    let before = talk.lock().unwrap().messages();
    let thought = think::think(
        before,
        &heard.with_notes(&[]),
        text,
        &mut |messages| llm::chat(model, messages, tools),
        &mut |call| act(call, tools::call_for_model),
    );
    let seconds = start.elapsed().as_secs_f64();
    match thought {
        Ok(t) => {
            let tokens: u64 = t.replies.iter().map(|r| r.tokens).sum();
            note!("{} thought {} time(s), {tokens} tokens ({seconds:.2} s)", process::now(), t.replies.len());
            if t.answer.is_some() {
                talk.lock().unwrap().add(t.exchange);
            }
            t.answer
        }
        Err(e) => {
            note!("{} the model failed: {e} ({seconds:.2} s)", process::now());
            Some(STUCK.into())
        }
    }
}

fn say(text: &str) -> Result<(), String> {
    send(&format!("{{\"answer\": true, \"text\": {}}}", json::text(text)))
}

/// Opens the model, and answers what needs it, one at a time. It has a thread of its own, for the lines of the engine and
/// what needs no model never to wait.
fn thinker(queue: Receiver<Heard>, talk: &Mutex<Talk>) -> Result<(), String> {
    let tools = tools::list::all(&[]);
    let mut without = UNKNOWN;
    let server = if Server::installed().is_none() {
        send("{\"model\": \"missing\"}")?;
        None
    } else {
        send("{\"model\": \"loading\"}")?;
        let first = [Talk::default().messages(), vec![talk::user("Oi.")]].concat();
        let server = Server::open(&first, &tools);
        send(if server.is_ok() { "{\"model\": \"ready\"}" } else { "{\"model\": \"failed\"}" })?;
        server
            .inspect_err(|e| {
                note!("{} the model did not open: {e}", process::now());
                without = NO_MODEL;
            })
            .ok()
    };
    for heard in queue {
        // again, if the answer to another one has just ended it
        send("{\"thinking\": true}")?;
        let answer = match &server {
            Some(server) => ask(&server.address, &tools, &heard, talk),
            None => Some(if matches!(heard, Heard::Ask { lost: true, .. }) { LOST } else { without }.into()),
        };
        match answer {
            Some(text) => say(&text)?,
            None => send("{\"thinking\": false}")?,
        }
    }
    Ok(())
}

/// The code the engine ended with.
fn run(mut args: Vec<String>) -> Result<i32, String> {
    if args.is_empty() {
        args = ["--mic", "--text"].map(String::from).to_vec();
    }
    let listens = args.iter().any(|a| a == "--text");
    let program = std::env::current_exe().unwrap_or_default().with_file_name("luna_engine.exe");
    let mut command = Command::new(&program);
    // its messages go straight to stderr
    command.args(args).stdin(Stdio::null()).stdout(Stdio::piped());
    let mut engine = process::spawn(&mut command).map_err(|e| format!("{}: {e}", program.display()))?;
    let talk = Arc::new(Mutex::new(Talk::default()));
    let (to_think, queue) = channel();
    let thinking = listens.then(|| {
        let talk = talk.clone();
        std::thread::spawn(move || {
            if let Err(e) = thinker(queue, &talk) {
                note!("error: {e}");
                std::process::exit(1);
            }
        })
    });
    let mut ear = Ear::default();
    for line in BufReader::new(engine.stdout.take().unwrap()).lines() {
        let line = line.map_err(|e| format!("luna_engine: {e}"))?;
        send(&line)?;
        let Some(heard) = ear.line(&line) else { continue };
        match settle(&heard, &talk) {
            Next::Say(text) => say(&text)?,
            Next::Nothing => {}
            Next::Think => {
                send("{\"thinking\": true}")?;
                to_think.send(heard).map_err(|e| e.to_string())?;
            }
        }
    }
    let end = engine.wait().map_err(|e| format!("luna_engine: {e}"))?;
    // the end of a file: what was asked is still answered
    if end.success() {
        drop(to_think);
        let _ = thinking.map(|t| t.join());
    }
    Ok(end.code().unwrap_or(1))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let end = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["--version"] => return println!("luna_brain {}", env!("CARGO_PKG_VERSION")),
        ["--cases", file] => cases::run(file.as_ref()).map(|_| 0),
        _ => run(args),
    };
    match end {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            note!("error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    /// Those that compared the models: what the brain settles alone is what each of them expects.
    #[test]
    fn the_cases_of_brain_bench() {
        let (mut known, mut settled) = (0, 0);
        for case in include_str!("../brain_bench/cases.jsonl").lines().map(|l| serde_json::from_str::<Value>(l).unwrap()) {
            let id = case["id"].as_str().unwrap();
            let mut lines = case["lines"].as_array().unwrap().clone();
            lines.last_mut().unwrap()["follow_up"] = case["follow_up"].clone();
            let mut ear = Ear::default();
            let heard = lines.iter().filter_map(|l| ear.line(&l.to_string())).next_back();
            let expected = |what: &str| case["expect"].as_array().unwrap().iter().any(|e| e[what] == true);
            let Some(Heard::Ask { text, .. }) = &heard else {
                let what = if heard.is_none() { "drop" } else if heard == Some(Heard::Repeat) { "repeat" } else { "ignore" };
                assert!(expected(what), "{id}: {what}");
                settled += 1;
                continue;
            };
            assert!(!expected("drop") && !expected("repeat"), "{id}");
            let Some(call) = shortcut::find(text) else { continue };
            // [tool, {argument: [the values that are right]}], where "" is without it and "*" is any
            let right = |c: &Value| {
                let is = |value: Option<&Value>, allowed: &Value| {
                    let allowed = allowed.as_array().unwrap();
                    allowed.iter().any(|a| if *a == "" { value.is_none() } else { *a == "*" || Some(a) == value })
                };
                let args = c[1].as_object().unwrap();
                c[0] == call.0
                    && args.iter().all(|(k, allowed)| is(call.1.get(k), allowed))
                    && call.1.as_object().unwrap().keys().all(|k| args.contains_key(k))
            };
            let calls = |e: &Value| e["calls"].as_array().is_some_and(|c| c.len() == 1 && right(&c[0]));
            assert!(case["expect"].as_array().unwrap().iter().any(calls), "{id}: {call:?}");
            known += 1;
        }
        assert!(known >= 20 && settled == 4, "{known} {settled}");
    }

    #[test]
    fn what_needs_no_model() {
        let talk = Mutex::new(Talk::default());
        let ask = |text: &str, lost| settle(&Heard::Ask { text: text.into(), unsure: true, lost }, &talk);
        assert!(matches!(ask("Que horas são?", false), Next::Say(t) if t.contains('h')));
        assert_eq!(ask("Pausa a música.", false), Next::Say("Ainda não sei mexer com música.".into()));
        // the model hears of both: the instructions, and four messages of each
        assert_eq!(talk.lock().unwrap().messages().len(), 9);
        assert_eq!(ask("O que você sabe fazer?", false), Next::Say(tools::ABOUT.into()));
        assert_eq!([ask("Que horas são?", true), ask("Conta uma história.", false)], [Next::Think, Next::Think]);
        assert_eq!(settle(&Heard::Ignore, &talk), Next::Nothing);
        assert_eq!(settle(&Heard::Repeat, &talk), Next::Say(REPEAT.into()));
    }

    #[test]
    fn a_command_and_a_model() {
        use crate::llm::tests::{delta, end, events, server};
        let call = delta(json!({"tool_calls": [{"index": 0, "function": {"name": "datetime", "arguments": "{\"what\": \"date\"}"}}]}));
        let ignore = delta(json!({"tool_calls": [{"index": 0, "function": {"name": "ignore", "arguments": "{}"}}]}));
        let text = |t: &str| events(&[delta(json!({"content": t})), end("stop")]);
        let (address, asked) = server(vec![
            events(&[call, end("tool_calls")]),
            text("Faltam 3 dias."),
            events(&[ignore, end("tool_calls")]),
            text("De nada!"),
            "HTTP/1.1 500 x\r\n\r\n".into(),
        ]);
        let talk = Mutex::new(Talk::default());
        let answer = |text: &str, unsure| {
            ask(&address, &tools::list::all(&[]), &Heard::Ask { text: text.into(), unsure, lost: false }, &talk)
        };
        assert_eq!(answer("Quanto falta pro Natal?", true).as_deref(), Some("Faltam 3 dias."));
        assert_eq!(answer("E aí ela saiu.", false), None);
        assert_eq!(answer("Obrigada.", false).as_deref(), Some("De nada!"));
        assert_eq!(answer("Oi.", false).as_deref(), Some(STUCK));
        let asked = asked.join().unwrap();
        // the notes only while it thinks; what was looked up, in the second time; and what was not for Luna, never again
        assert!(asked[0].contains("[transcrição incerta]\\nQuanto falta") && asked[1].contains("\"tool_call_id\""));
        assert!(asked[3].contains("\"Quanto falta") && asked[3].contains("Faltam 3 dias.") && !asked[3].contains("ela saiu"));
    }
}
