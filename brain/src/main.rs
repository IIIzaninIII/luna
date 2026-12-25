//! luna_brain — opens `luna_engine`, which listens, and a language model; understands what was said, does it and answers.
//!
//!   luna_brain                              the microphone, as in `luna_engine --mic --text`
//!   luna_brain [the options of luna_engine] the same, with them (without --text there is nothing to understand)
//!   luna_brain --cases FILE [small]         the cases of brain_bench, with tools that do nothing (see cases.rs)
//!   luna_brain --version
//!
//! The lines of the engine go on to stdout as they came, with those of the brain among them:
//!   {"answer": true, "text": "São 14h32."}
//!   {"thinking": true}     the model has something to answer; false: it was nothing to answer, or not for Luna
//!   {"model": "loading"}   and then "ready", or "failed"; "missing" if it is not installed; "closed" to leave the GPU
//!                          free, until somebody calls
//!   {"ear": "loading"}     the engine fell, and is opening again
//! After an answer, it asks the engine to listen for some seconds with no "ei luna".
//! In stderr are the messages of both, which never have what was said.

mod cases;
mod heard;
mod keeper;
mod llm;
mod persona;
mod room;
mod server;
mod shortcut;
mod talk;
mod think;
mod tools;

use std::io::{BufRead, BufReader, Write};
use std::process::{ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use luna_common::{json, note, process, send};

use heard::{Ear, Heard};
use keeper::{Keeper, LIVED, Why};
use llm::{Address, Call};
use talk::Talk;

/// How long the engine listens after an answer, with no "ei luna".
const FOLLOW_UP_S: u32 = 5;

const REPEAT: &str = "Não entendi. Pode repetir?";
const LOST: &str = "Perdi um pedaço do que você disse. Pode repetir?";
const UNKNOWN: &str = "Isso eu ainda não sei fazer.";
const NO_MODEL: &str = "Agora só consigo o básico, porque o modelo de linguagem não abriu.";
const FULL: &str = "Fechei o modelo de linguagem para deixar a placa de vídeo livre para o programa em tela cheia. Por \
                    enquanto, só sei a hora, a data e o volume.";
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
    let (text, follow_up) = match heard {
        Heard::Ignore => return Next::Nothing,
        Heard::Repeat => return Next::Say(REPEAT.into()),
        // what is missing could change all of it
        Heard::Ask { lost: true, .. } => return Next::Think,
        // and here it may be the TV
        Heard::Ask { unsure: true, follow_up: true, .. } => return Next::Think,
        Heard::Ask { text, follow_up, .. } => (text, *follow_up),
    };
    if shortcut::about(text) {
        talk.lock().unwrap().add(vec![talk::user(text), talk::luna(tools::ABOUT)]);
        return Next::Say(tools::ABOUT.into());
    }
    // `unsure` stops nothing here: a whole sentence of the shortcut is hardly a mistake, and all it does can be undone
    let mut call = shortcut::find(text);
    if call.is_none() && follow_up {
        call = shortcut::after(&talk.lock().unwrap().messages(), text);
    }
    let Some(call) = call else { return Next::Think };
    let said = act(&call, tools::call);
    let mut exchange = vec![talk::user(text)];
    exchange.extend(talk::called(&[call], std::slice::from_ref(&said), ""));
    exchange.push(talk::luna(&said));
    talk.lock().unwrap().add(exchange);
    Next::Say(said)
}

/// What the model says to it, or None if it was not for Luna. The error is whether something was already done.
fn ask(model: &Address, tools: &serde_json::Value, heard: &Heard, talk: &Mutex<Talk>) -> Result<Option<String>, bool> {
    let Heard::Ask { text, .. } = heard else { return Ok(None) };
    let mut done = false;
    let start = Instant::now();
    let before = talk.lock().unwrap().messages();
    let thought = think::think(
        before,
        &heard.with_notes(&[]),
        text,
        &mut |messages| llm::chat(model, messages, tools),
        &mut |call| {
            done = true;
            act(call, tools::call_for_model)
        },
    );
    let seconds = start.elapsed().as_secs_f64();
    match thought {
        Ok(t) => {
            let tokens: u64 = t.replies.iter().map(|r| r.tokens).sum();
            note!("{} thought {} time(s), {tokens} tokens ({seconds:.2} s)", process::now(), t.replies.len());
            if let Some(e) = t.failed {
                note!("{} the model failed after a tool: {e}", process::now());
            }
            if t.answer.is_some() {
                talk.lock().unwrap().add(t.exchange);
            }
            Ok(t.answer)
        }
        Err(e) => {
            note!("{} the model failed: {e} ({seconds:.2} s)", process::now());
            Err(done)
        }
    }
}

/// The stdin of the engine, which takes orders from the microphone's mode only.
type Orders = Mutex<Option<ChildStdin>>;

/// Says it, and then the engine listens for what may come after it.
fn say(text: &str, orders: &Orders) -> Result<(), String> {
    send(&format!("{{\"answer\": true, \"text\": {}}}", json::text(text)))?;
    if let Some(engine) = orders.lock().unwrap().as_mut() {
        // an error: it fell, and is opening again
        let _ = engine.write_all(format!("follow_up {FOLLOW_UP_S}\n").as_bytes());
    }
    Ok(())
}

/// Why there is no answer. If nobody called Luna, it may have been the TV, and she says nothing.
fn excuse(heard: &Heard, why: &str) -> Option<String> {
    (!matches!(heard, Heard::Ask { follow_up: true, .. })).then(|| why.into())
}

/// The same, with the model that is open, or why there is none.
fn think(keeper: &mut Keeper, heard: &Heard, talk: &Mutex<Talk>) -> Result<Option<String>, String> {
    for first in [true, false] {
        keeper.look(true)?;
        let model = match keeper.model() {
            Ok(model) => model,
            Err(_) if matches!(heard, Heard::Ask { lost: true, .. }) => return Ok(excuse(heard, LOST)),
            Err(Why::FullScreen) => return Ok(excuse(heard, FULL)),
            Err(Why::Missing) => return Ok(excuse(heard, UNKNOWN)),
            Err(Why::Failed | Why::Unused) => return Ok(excuse(heard, NO_MODEL)),
        };
        match ask(&model, &keeper.tools, heard, talk) {
            Ok(answer) => {
                keeper.answered();
                return Ok(answer);
            }
            // it fell: another one may answer, if nothing is done twice
            Err(done) if !keeper.failed() || done || !first => {
                return Ok(if done { Some(STUCK.into()) } else { excuse(heard, STUCK) });
            }
            Err(_) => {}
        }
    }
    unreachable!("the second time returns")
}

enum Event {
    /// Somebody said "ei luna": the model may start to open before the end of the sentence.
    Called,
    Ask(Heard),
}

/// Keeps the model, and answers what needs it, one at a time. It has a thread of its own, for the lines of the engine and
/// what needs no model never to wait.
fn thinker(queue: Receiver<Event>, talk: &Mutex<Talk>, ear: Arc<AtomicU32>, orders: &Orders) -> Result<(), String> {
    let first = [Talk::default().messages(), vec![talk::user("Oi.")]].concat();
    let mut keeper = Keeper::new(first, tools::list::all(&[]), ear);
    keeper.look(true)?;
    loop {
        let heard = match queue.recv_timeout(Duration::from_secs(1)) {
            Ok(Event::Ask(heard)) => heard,
            Ok(Event::Called) => {
                keeper.look(true)?;
                continue;
            }
            Err(RecvTimeoutError::Timeout) => {
                keeper.look(false)?;
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        };
        // again, if the answer to another one has just ended it
        send("{\"thinking\": true}")?;
        match think(&mut keeper, &heard, talk)? {
            Some(text) => say(&text, orders)?,
            None => send("{\"thinking\": false}")?,
        }
    }
}

/// The code the engine ended with.
fn run(mut args: Vec<String>) -> Result<i32, String> {
    if args.is_empty() {
        args = ["--mic", "--text"].map(String::from).to_vec();
    }
    let has = |option: &str| args.iter().any(|a| a == option);
    let (listens, live) = (has("--text"), has("--mic"));
    let program = std::env::current_exe().unwrap_or_default().with_file_name("luna_engine.exe");
    let mut command = Command::new(&program);
    // its messages go straight to stderr
    command.args(args).stdin(if live { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped());
    let talk = Arc::new(Mutex::new(Talk::default()));
    let orders = Arc::new(Orders::default());
    let ear = Arc::new(AtomicU32::new(0));
    let (events, queue) = channel();
    let mut queue = Some(queue);
    let mut thinking = None;
    loop {
        let start = Instant::now();
        let mut engine = process::spawn(&mut command).map_err(|e| format!("{}: {e}", program.display()))?;
        ear.store(engine.id(), Relaxed);
        *orders.lock().unwrap() = engine.stdin.take();
        if let (true, Some(queue)) = (listens, queue.take()) {
            let (talk, ear, orders) = (talk.clone(), ear.clone(), orders.clone());
            thinking = Some(std::thread::spawn(move || {
                if let Err(e) = thinker(queue, &talk, ear, &orders) {
                    note!("error: {e}");
                    std::process::exit(1);
                }
            }));
        }
        listen(engine.stdout.take().unwrap(), &events, &talk, &orders)?;
        let end = engine.wait().map_err(|e| format!("luna_engine: {e}"))?;
        ear.store(0, Relaxed);
        if end.success() || !live || start.elapsed() < LIVED {
            // the end of a file: what was asked is still answered
            drop(events);
            if let (true, Some(thinking)) = (end.success(), thinking) {
                let _ = thinking.join();
            }
            return Ok(end.code().unwrap_or(1));
        }
        note!("{} luna_engine fell ({end}): opening it again", process::now());
        send("{\"ear\": \"loading\"}")?;
    }
}

/// The lines of the engine, until it ends.
fn listen(from: ChildStdout, events: &Sender<Event>, talk: &Mutex<Talk>, orders: &Orders) -> Result<(), String> {
    let mut ear = Ear::default();
    for line in BufReader::new(from).lines() {
        let line = line.map_err(|e| format!("luna_engine: {e}"))?;
        send(&line)?;
        // with no --text, nobody takes them
        if line.starts_with("{\"det\": true") {
            let _ = events.send(Event::Called);
        }
        let Some(heard) = ear.line(&line) else { continue };
        match settle(&heard, talk) {
            Next::Say(text) => say(&text, orders)?,
            Next::Nothing => send("{\"thinking\": false}")?,
            Next::Think => {
                send("{\"thinking\": true}")?;
                events.send(Event::Ask(heard)).map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let end = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["--version"] => return println!("luna_brain {}", env!("CARGO_PKG_VERSION")),
        ["--cases", file] => cases::run(file.as_ref(), false).map(|_| 0),
        ["--cases", file, "small"] => cases::run(file.as_ref(), true).map(|_| 0),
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
        let ask = |text: &str, lost| settle(&Heard::Ask { text: text.into(), unsure: true, lost, follow_up: false }, &talk);
        assert!(matches!(ask("Que horas são?", false), Next::Say(t) if t.contains('h')));
        assert_eq!(ask("Pausa a música.", false), Next::Say("Ainda não sei mexer com música.".into()));
        // the model hears of both: the instructions, and four messages of each
        assert_eq!(talk.lock().unwrap().messages().len(), 9);
        assert_eq!(ask("O que você sabe fazer?", false), Next::Say(tools::ABOUT.into()));
        assert_eq!([ask("Que horas são?", true), ask("Conta uma história.", false)], [Next::Think, Next::Think]);
        assert_eq!(settle(&Heard::Ignore, &talk), Next::Nothing);
        // it was not about the volume
        let loud = Heard::Ask { text: "Tá muito alto.".into(), unsure: false, lost: false, follow_up: true };
        assert_eq!(settle(&loud, &talk), Next::Think);
        assert_eq!(settle(&Heard::Repeat, &talk), Next::Say(REPEAT.into()));
        // with nobody having called, only what was clearly said
        let follow_up = |unsure| Heard::Ask { text: "Que horas são?".into(), unsure, lost: false, follow_up: true };
        assert!(matches!(settle(&follow_up(false), &talk), Next::Say(_)) && settle(&follow_up(true), &talk) == Next::Think);
        assert!(excuse(&follow_up(true), STUCK).is_none() && excuse(&Heard::Repeat, STUCK).is_some());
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
            let heard = Heard::Ask { text: text.into(), unsure, lost: false, follow_up: text.starts_with('E') };
            ask(&address, &tools::list::all(&[]), &heard, &talk)
        };
        assert_eq!(answer("Quanto falta pro Natal?", true), Ok(Some("Faltam 3 dias.".into())));
        assert_eq!(answer("E aí ela saiu.", false), Ok(None));
        assert_eq!(answer("Obrigada.", false), Ok(Some("De nada!".into())));
        assert_eq!(answer("Oi.", false), Err(false));
        let asked = asked.join().unwrap();
        // the notes only while it thinks; what was looked up, in the second time; and what was not for Luna, never again
        assert!(asked[0].contains("[transcrição incerta]\\nQuanto falta") && asked[1].contains("\"tool_call_id\""));
        assert!(asked[2].contains("chame ignore]\\nE aí ela saiu."));
        assert!(asked[3].contains("\"Quanto falta") && asked[3].contains("Faltam 3 dias.") && !asked[3].contains("ela saiu"));
    }
}
