//! luna_brain — opens `luna_engine`, which listens, and a language model; understands what was said, does it and answers.
//!
//!   luna_brain                              the microphone, as in `luna_engine --mic --text`
//!   luna_brain [the options of luna_engine] the same, with them (without --text there is nothing to understand)
//!   luna_brain --cases FILE [small]         the cases of brain_bench, with tools that do nothing (see cases.rs)
//!   luna_brain --learn FILE [small]         what it would remember of the conversations of brain_bench, with nobody asking
//!   luna_brain --spotify CLIENT_ID          connects the Spotify of the user, in the browser (see login.rs)
//!   luna_brain --version
//!
//! The lines of the engine go on to stdout as they came, with those of the brain among them:
//!   {"answer": true, "text": "São 14h32."}
//!   {"thinking": true}     the model has something to answer; false: it was nothing to answer, or not for Luna
//!   {"model": "loading"}   and then "ready" (small: there is little memory for the best one; instead: the one that was
//!                          chosen does not open), or "failed"; "missing" if it is not installed; "closed" to leave the GPU
//!                          free, until somebody calls
//!   {"ear": "loading"}     the engine fell, and is opening again
//!   {"alarm": true}        it rings, until somebody stops it: by voice, or with "quiet" in the stdin; false: not anymore
//!   {"kept": true, "corrected": false, "text": "Gosto de samba"}   it is now in the memory, and nobody asked for that
//! After an answer, it asks the engine to listen for some seconds with no "ei luna".
//! With LUNA_SILENT in the environment, alarms have no sound and no notification.
//! In stderr are the messages of both, which never have what was said.

mod cases;
mod heard;
mod keeper;
mod learn;
mod llm;
mod login;
mod persona;
mod room;
mod server;
mod shortcut;
mod talk;
mod think;
mod tools;
mod web;

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use luna_common::llms::Llm;
use luna_common::{files, json, note, process, send, settings};
use serde_json::Value;

use heard::{Ear, Heard};
use keeper::{Keeper, LIVED, Why};
use llm::{Address, Call, Stop};
use server::{Wish, open_ear};
use talk::Talk;
use tools::machine::Windows;
use tools::memory::{Memory, Rules};
use tools::{Tick, Tools};

/// How long the engine listens after an answer, with no "ei luna".
const FOLLOW_UP_S: u32 = 5;

/// With nobody speaking for this long after an answer, the conversation stopped: the engine is not listening anymore.
const STOPPED: Duration = Duration::from_secs(FOLLOW_UP_S as u64 + 3);

const REPEAT: &str = "Não entendi. Pode repetir?";
const LOST: &str = "Perdi um pedaço do que você disse. Pode repetir?";
const UNKNOWN: &str = "Isso eu ainda não sei fazer.";
const NO_MODEL: &str = "Agora só consigo o básico, porque o modelo de linguagem não abriu.";
const FULL: &str = "Fechei o modelo de linguagem para deixar a placa de vídeo livre para o programa em tela cheia. Por \
                    enquanto, só entendo os pedidos mais simples.";
/// What the model has to know while it rings.
const RINGING: &str = "agora: o alarme está tocando";
/// Before what Luna says with nobody asking: some models want somebody else to speak first.
const NOBODY: &str = "[ninguém falou: chegou a hora de um aviso]";
const STUCK: &str = "Não consegui pensar nisso agora. Pode tentar de novo?";

/// Does it, and what to say. The log has which tool it was, and never what was said.
fn act(call: &Call, how: impl Fn(&Call) -> Result<String, String>) -> String {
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

/// Adds it to the conversation, which forgets what the memory has just forgotten.
fn add(exchange: Vec<Value>, talk: &Mutex<Talk>, tools: &Tools) {
    let mut talk = talk.lock().unwrap();
    if tools.forgot() {
        talk.clear();
    }
    talk.add(exchange);
}

/// The conversation forgets what was changed in the window, before anything is made of it.
fn agree(talk: &Mutex<Talk>, tools: &Tools) {
    if tools.forgot() {
        talk.lock().unwrap().clear();
    }
}

/// What needs no model.
fn settle(heard: &Heard, talk: &Mutex<Talk>, tools: &Tools) -> Next {
    let (text, unsure, follow_up) = match heard {
        Heard::Ignore => return Next::Nothing,
        Heard::Repeat => return Next::Say(REPEAT.into()),
        // what is missing could change all of it
        Heard::Ask { lost: true, .. } => return Next::Think,
        Heard::Ask { text, unsure, follow_up, .. } => (text, *unsure, *follow_up),
    };
    agree(talk, tools);
    // no model has a say in it
    if let tools::Heard::Say(said) = tools.hear(text, unsure, follow_up) {
        add(vec![talk::user(text), talk::luna(&said)], talk, tools);
        return Next::Say(said);
    }
    // it may be the TV
    if unsure && follow_up {
        return Next::Think;
    }
    if shortcut::about(text) {
        talk.lock().unwrap().add(vec![talk::user(text), talk::luna(tools::ABOUT)]);
        return Next::Say(tools::ABOUT.into());
    }
    // `unsure` stops nothing here: a whole sentence of the shortcut is hardly a mistake, and all it does can be undone
    let mut call = tools.find(text);
    if call.is_none() && follow_up {
        call = shortcut::after(&talk.lock().unwrap().messages(), text);
    }
    call.map_or(Next::Think, |call| Next::Say(alone(text, call, talk, tools)))
}

/// Does what was asked for with no model, which reads of it later, and gives what to say.
fn alone(text: &str, call: Call, talk: &Mutex<Talk>, tools: &Tools) -> String {
    tools.begin(vec![text.into()], false);
    let said = act(&call, |c| tools.call(c));
    let mut exchange = vec![talk::user(text)];
    let read = tools::kept(&call.0, &said).to_string();
    exchange.extend(talk::called(&[call], &[&read], ""));
    exchange.push(talk::luna(&read));
    add(exchange, talk, tools);
    said
}

/// With no model: music by its name, if somebody called Luna. There is nobody to ask in the middle of a game.
fn music(heard: &Heard, talk: &Mutex<Talk>, tools: &Tools) -> Option<String> {
    let Heard::Ask { text, follow_up: false, .. } = heard else { return None };
    Some(alone(text, heard.music()?, talk, tools))
}

/// What the model says to it, or None if it was not for Luna. The error is whether something was already done. `model`: where
/// it is, and what it is told when nobody called.
fn ask(
    model: (&Address, &str),
    list: &Value,
    heard: &Heard,
    talk: &Mutex<Talk>,
    tools: &Tools,
) -> Result<Option<String>, bool> {
    let Heard::Ask { text, unsure, follow_up, .. } = heard else { return Ok(None) };
    let mut done = false;
    let start = Instant::now();
    agree(talk, tools);
    let before = talk.lock().unwrap().messages();
    let said = [vec![text.clone()], talk::said(&before)].concat();
    let called = !follow_up || !unsure && talk::offered(&before);
    let before = talk::with_memory(before, tools.memory());
    let about = tools.remembers(text);
    let now: Vec<&str> = tools.ringing().0.then_some(RINGING).into_iter().chain(about.as_deref()).collect();
    let thought = think::think(
        before,
        &heard.with_notes(&now, model.1),
        text,
        heard.music(),
        &mut |messages| llm::chat(model.0, messages, list),
        &mut |call| {
            if !std::mem::replace(&mut done, true) {
                tools.begin(said.clone(), called);
            }
            act(call, |c| tools.call_for_model(c))
        },
    );
    let seconds = start.elapsed().as_secs_f64();
    match thought {
        Ok(t) => {
            let tokens: u64 = t.replies.iter().map(|r| r.tokens).sum();
            let helped = if t.helped { ", and only talked" } else { "" };
            note!("{} thought {} time(s), {tokens} tokens{helped} ({seconds:.2} s)", process::now(), t.replies.len());
            if let Some(e) = &t.failed {
                note!("{} the model failed after a tool: {e}", process::now());
            }
            if t.answer.is_some() {
                let learn = learn::worth(heard, &t) && tools.learns(called);
                add(t.exchange, talk, tools);
                if learn {
                    talk.lock().unwrap().tell(text);
                }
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

/// The engine listens for some seconds, with no "ei luna".
fn follow_up(orders: &Orders) {
    if let Some(engine) = orders.lock().unwrap().as_mut() {
        // an error: it fell, and is opening again
        let _ = engine.write_all(format!("follow_up {FOLLOW_UP_S}\n").as_bytes());
    }
}

/// Says it, and then the engine listens for what may come after it.
fn say(text: &str, orders: &Orders) -> Result<(), String> {
    send(&format!("{{\"answer\": true, \"text\": {}}}", json::text(text)))?;
    follow_up(orders);
    Ok(())
}

/// What Luna says with nobody asking: the reminders and the timers.
fn clock(tools: &Tools, talk: &Mutex<Talk>, orders: &Orders) -> Result<(), String> {
    let (mut rings, mut listened) = (false, Instant::now());
    loop {
        let tick = tools.tick(Tools::now());
        if let Some(Tick::Alarm(text) | Tick::Say(text)) = &tick {
            // "de novo", or "e agora?"
            talk.lock().unwrap().add(vec![talk::user(NOBODY), talk::luna(text)]);
            say(text, orders)?;
            listened = Instant::now();
        }
        let (alarm, sound) = tools.ringing();
        if alarm != rings {
            rings = alarm;
            send(&format!("{{\"alarm\": {rings}}}"))?;
        }
        // for "para" to be enough
        if sound && listened.elapsed().as_secs() >= FOLLOW_UP_S.into() {
            follow_up(orders);
            listened = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The orders of the window.
fn window(tools: &Tools) {
    for line in std::io::stdin().lines().map_while(Result::ok) {
        if line.trim() == "quiet" {
            tools.quiet();
        }
    }
}

/// Why there is no answer. If nobody called Luna, it may have been the TV, and she says nothing.
fn excuse(heard: &Heard, why: &str) -> Option<String> {
    (!matches!(heard, Heard::Ask { follow_up: true, .. })).then(|| why.into())
}

/// The same, with the model that is open, or why there is none.
fn think(keeper: &mut Keeper, heard: &Heard, talk: &Mutex<Talk>, tools: &Tools) -> Result<Option<String>, String> {
    for first in [true, false] {
        keeper.look(true)?;
        let (address, model) = match keeper.model() {
            Ok(model) => model,
            Err(_) if let Some(said) = music(heard, talk, tools) => return Ok(Some(said)),
            Err(_) if matches!(heard, Heard::Ask { lost: true, .. }) => return Ok(excuse(heard, LOST)),
            Err(Why::FullScreen) => return Ok(excuse(heard, FULL)),
            Err(Why::Missing) => return Ok(excuse(heard, UNKNOWN)),
            Err(Why::Failed | Why::Unused) => return Ok(excuse(heard, NO_MODEL)),
        };
        match ask((&address, open_ear(model)), &keeper.list, heard, talk, tools) {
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
fn thinker(
    queue: Receiver<Event>,
    talk: &Mutex<Talk>,
    ear: Arc<AtomicU32>,
    orders: &Orders,
    tools: Arc<Tools>,
    (wish, idle): (Wish, Option<Duration>),
    stop: &Stop,
) -> Result<(), String> {
    let first = talk::with_memory(talk.lock().unwrap().messages(), tools.memory());
    let first = [first, vec![talk::user("Oi.")]].concat();
    let mut keeper = Keeper::new(wish, idle, first, tools.clone(), ear);
    keeper.look(true)?;
    let (mut spoke, mut quiet) = (stop.now(), Instant::now());
    loop {
        let heard = match queue.recv_timeout(Duration::from_secs(1)) {
            Ok(Event::Ask(heard)) => heard,
            Ok(Event::Called) => {
                keeper.look(true)?;
                continue;
            }
            Err(RecvTimeoutError::Timeout) => {
                keeper.look(false)?;
                let now = stop.now();
                if now != spoke {
                    (spoke, quiet) = (now, Instant::now());
                }
                if quiet.elapsed() > STOPPED
                    && let Ok((address, _)) = keeper.model()
                    && learn::waits(talk, &tools)
                    && let Some(question) = learn::look(&address, &keeper.list, talk, &tools, stop, spoke)?
                {
                    say(&question, orders)?;
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        };
        // again, if the answer to another one has just ended it
        send("{\"thinking\": true}")?;
        match think(&mut keeper, &heard, talk, &tools)? {
            Some(text) => say(&text, orders)?,
            None => send("{\"thinking\": false}")?,
        }
        quiet = Instant::now();
    }
}

/// One of the threads that never end by themselves, but for an error: nobody reads what this program writes.
fn forever(what: impl FnOnce() -> Result<(), String> + Send + 'static) -> JoinHandle<()> {
    std::thread::spawn(move || {
        if let Err(e) = what() {
            note!("error: {e}");
            std::process::exit(1);
        }
    })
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
    // what is wrong with the file is said by the engine, which does not open
    let saved = settings::read(&settings::path()).ok().flatten().unwrap_or_default();
    let number = |key| settings::value(&saved, key).as_f64().unwrap_or_default();
    let text = |key| settings::value(&saved, key).as_str().unwrap_or_default().to_string();
    let name = text("llm");
    let wish = Wish { own: Llm::own(&name), name, memory: number("llm-memory-gb") };
    let idle = Some(number("llm-idle-min")).filter(|m| *m > 0.0).map(|m| Duration::from_secs_f64(m * 60.0));
    let remembers = settings::value(&saved, "memory") == true;
    let talk = Arc::new(Mutex::new(Talk::new(&text("persona"), remembers)));
    let orders = Arc::new(Orders::default());
    let ear = Arc::new(AtomicU32::new(0));
    // with the sound of a file, what is asked for ends with it
    let file: Option<PathBuf> = (live && listens).then(|| files::home().join("reminders.json"));
    let folder = file.is_some().then(|| files::home().join("memory"));
    let memory = remembers.then(|| Memory::open(folder, Rules::read(&saved)).watching(settings::path()));
    let tools = Arc::new(Tools::new(Windows::new(), file, memory));
    if live && listens {
        let (t, talk, orders) = (tools.clone(), talk.clone(), orders.clone());
        forever(move || clock(&t, &talk, &orders));
        let t = tools.clone();
        std::thread::spawn(move || window(&t));
    }
    let stop = Arc::new(Stop::default());
    let (events, queue) = channel();
    let mut queue = Some(queue);
    let mut thinking = None;
    loop {
        let start = Instant::now();
        let mut engine = process::spawn(&mut command).map_err(|e| format!("{}: {e}", program.display()))?;
        ear.store(engine.id(), Relaxed);
        *orders.lock().unwrap() = engine.stdin.take();
        if let (true, Some(queue)) = (listens, queue.take()) {
            let (talk, ear, orders, tools, stop) = (talk.clone(), ear.clone(), orders.clone(), tools.clone(), stop.clone());
            let how = (wish.clone(), idle);
            thinking = Some(forever(move || thinker(queue, &talk, ear, &orders, tools, how, &stop)));
        }
        listen(engine.stdout.take().unwrap(), &events, &talk, &orders, &tools, &stop)?;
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
fn listen(
    from: ChildStdout,
    events: &Sender<Event>,
    talk: &Mutex<Talk>,
    orders: &Orders,
    tools: &Tools,
    stop: &Stop,
) -> Result<(), String> {
    let mut ear = Ear::default();
    for line in BufReader::new(from).lines() {
        let line = line.map_err(|e| format!("luna_engine: {e}"))?;
        send(&line)?;
        if ["{\"det\": true", "{\"speech_start\"", "{\"transcript\""].iter().any(|s| line.starts_with(s)) {
            stop.stop();
        }
        // with no --text, nobody takes them
        if line.starts_with("{\"det\": true") {
            tools.called();
            let _ = events.send(Event::Called);
        }
        let Some(heard) = ear.line(&line) else { continue };
        match settle(&heard, talk, tools) {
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
        ["--cases", file, ref how @ ..] if how.iter().all(|h| ["small", "memory"].contains(h)) => {
            cases::run(file.as_ref(), how.contains(&"small"), how.contains(&"memory")).map(|_| 0)
        }
        ["--spotify", client] => login::run(client),
        ["--learn", file, ref how @ ..] if how.iter().all(|h| *h == "small") => {
            cases::learn(file.as_ref(), !how.is_empty()).map(|_| 0)
        }
        // for another of these: see tools::machine::by_the_shell
        ["--open", what, how] => tools::machine::open_here(what, how != "back").map(|_| 0),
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
    use serde_json::json;

    use super::*;
    use crate::tools::tests::with;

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
                let what = if heard.is_none() {
                    "drop"
                } else if heard == Some(Heard::Repeat) {
                    "repeat"
                } else {
                    "ignore"
                };
                assert!(expected(what), "{id}: {what}");
                settled += 1;
                continue;
            };
            assert!(!expected("drop") && !expected("repeat"), "{id}");
            let Some(call) = shortcut::find(text) else { continue };
            let mut asked = call.1.clone();
            if call.0 == "timer" {
                let of = |unit: &str| call.1[unit].as_i64().unwrap_or(0);
                asked = json!({"seconds": of("hours") * 3600 + of("minutes") * 60 + of("seconds")});
            }
            // [tool, {argument: [the values that are right]}], where "" is without it, "*" is any and "~x" has x in it
            let right = |c: &Value| {
                let is = |value: Option<&Value>, allowed: &Value| {
                    let text = value.and_then(Value::as_str).map(shortcut::plain).unwrap_or_default();
                    let has = |a: &Value| a.as_str().and_then(|a| a.strip_prefix('~')).is_some_and(|a| text.contains(a));
                    let one = |a: &Value| if *a == "" { value.is_none() } else { *a == "*" || Some(a) == value || has(a) };
                    allowed.as_array().unwrap().iter().any(one)
                };
                let args = c[1].as_object().unwrap();
                c[0] == call.0
                    && args.iter().all(|(k, allowed)| is(asked.get(k), allowed))
                    && asked.as_object().unwrap().keys().all(|k| args.contains_key(k))
            };
            let calls = |e: &Value| e["calls"].as_array().is_some_and(|c| c.len() == 1 && right(&c[0]));
            assert!(case["expect"].as_array().unwrap().iter().any(calls), "{id}: {call:?}");
            known += 1;
        }
        assert!(known >= 20 && settled == 4, "{known} {settled}");
    }

    /// Nor by the sentences that need no model, which it reads later.
    #[test]
    fn the_name_of_a_song_is_not_in_the_conversation() {
        let (talk, (tools, fake)) = (Mutex::new(Talk::default()), with(&[]));
        fake.play("Rio Claro ZZ", "Gal Inventada ZZ");
        let heard = Heard::Ask { text: "Que música é essa?".into(), unsure: false, lost: false, follow_up: false };
        assert_eq!(settle(&heard, &talk, &tools), Next::Say("Está tocando Rio Claro ZZ, de Gal Inventada ZZ.".into()));
        let messages = json!(talk.lock().unwrap().messages()).to_string();
        assert!(messages.contains("Falei o nome da música") && !messages.contains("ZZ"));
    }

    #[test]
    fn music_with_no_model() {
        let (talk, (tools, _)) = (Mutex::new(Talk::default()), with(&[]));
        let ask = |text: &str, unsure, follow_up| {
            music(&Heard::Ask { text: text.into(), unsure, lost: false, follow_up }, &talk, &tools)
        };
        assert!(ask("Toca Gal Costa.", true, false).unwrap().contains("conecte o Spotify"));
        let others = [
            ask("Toca essa de novo.", false, false),
            ask("Toca Gal Costa.", false, true),
            ask("Conta uma história.", false, false),
        ];
        assert_eq!(others, [None, None, None]);
        assert_eq!(talk.lock().unwrap().messages().len(), 5);
    }

    #[test]
    fn what_needs_no_model() {
        let (talk, (tools, fake)) = (Mutex::new(Talk::default()), with(&["Word"]));
        let settle = |heard: &Heard, talk| super::settle(heard, talk, &tools);
        let ask = |text: &str, lost| settle(&Heard::Ask { text: text.into(), unsure: true, lost, follow_up: false }, &talk);
        assert!(matches!(ask("Que horas são?", false), Next::Say(t) if t.contains('h')));
        assert_eq!(ask("Pausa a música.", false), Next::Say("Não tem nada tocando.".into()));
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
        assert_eq!(ask("Abre a calculadora.", false), Next::Say("Abrindo a Calculadora.".into()));
        assert_eq!(fake.did.lock().unwrap()[..], ["open Calculadora"]);
    }

    /// The model asks for it, the program asks the user, and only the word does it.
    #[test]
    fn what_cannot_be_undone() {
        use crate::llm::tests::{delta, end, events, server};
        let call = |i: u32, name: &str, args: &str| json!({"index": i, "function": {"name": name, "arguments": args}});
        let both = [call(0, "close_app", "{\"name\": \"Word\"}"), call(1, "open_app", "{\"name\": \"Excel\"}")];
        let off = [call(0, "power", "{\"action\": \"off\"}")];
        let says = |calls: &[Value]| events(&[delta(json!({"tool_calls": calls})), end("tool_calls")]);
        let (address, asked) = server(vec![says(&both), says(&off)]);
        let (talk, (tools, fake)) = (Mutex::new(Talk::default()), with(&["Word"]));
        let heard = |text: &str, unsure, follow_up| Heard::Ask { text: text.into(), unsure, lost: false, follow_up };
        let ask = |text: &str| {
            super::ask((&address, heard::OPEN), &json!([]), &heard(text, false, false), &talk, &tools).unwrap().unwrap()
        };
        let settle = |text: &str, unsure| super::settle(&heard(text, unsure, true), &talk, &tools);
        let how = |word: &str| format!("Para confirmar, diga \"pode {word}\".");
        // the question is the last thing that is said
        assert_eq!(ask("Fecha o Word e abre o Excel."), format!("Abrindo o Excel. Fecho o Word? {}", how("fechar")));
        assert_eq!(settle("Sim.", false), Next::Say(how("fechar")));
        assert_eq!(settle("Pode fechar.", true), Next::Say(how("fechar")));
        // the TV, which only the model can tell
        assert_eq!(settle("E agora, o esporte.", false), Next::Think);
        assert_eq!(fake.did.lock().unwrap()[..], ["open Excel"]);
        assert_eq!(settle("Pode fechar.", false), Next::Say("Fechei o Word.".into()));
        assert_eq!(ask("Desliga o computador."), format!("Desligo o computador? {}", how("desligar")));
        assert_eq!(settle("Pode fechar.", false), Next::Think);
        assert_eq!(settle("Não.", false), Next::Say("Tá bom, não vou desligar.".into()));
        assert_eq!(settle("Pode desligar.", false), Next::Think);
        assert_eq!(fake.did.lock().unwrap()[..], ["open Excel", "close Word"]);
        drop(asked);
    }

    /// She says that she would keep it, and what comes next has no "ei luna". Of the TV, with no offer, she only asks.
    #[test]
    fn the_answer_to_an_offer() {
        use crate::llm::tests::{delta, end, events, server};
        let args = json!({"fact": "Moro em Rio Claro", "subject": "user", "kind": "none"}).to_string();
        let call = json!({"tool_calls": [{"index": 0, "function": {"name": "remember", "arguments": args}}]});
        let keep = events(&[delta(call), end("tool_calls")]);
        for (offer, unsure, kept) in [
            ("Isso não está na memória. Se você me disser, eu guardo.", false, true),
            ("Isso não está na memória. Se você me disser, eu guardo.", true, false),
        ] {
            let (address, _asked) = server(vec![keep.clone()]);
            let memory = Memory::open(None, Rules::read(&Default::default()));
            let tools = Tools::new(tools::tests::Fake::default(), None, Some(memory));
            let talk = Mutex::new(Talk::new("", true));
            talk.lock().unwrap().add(vec![talk::user("Você sabe onde eu moro?"), talk::luna(offer)]);
            let heard = Heard::Ask { text: "Eu moro em Rio Claro.".into(), unsure, lost: false, follow_up: true };
            let said = super::ask((&address, heard::OPEN), &json!([]), &heard, &talk, &tools).unwrap().unwrap();
            assert_eq!(said.starts_with("Guardei: "), kept, "{said}");
            assert_eq!(tools.memory().is_some(), kept);
            if !kept {
                assert!(said.ends_with("diga \"pode guardar\"."), "{said}");
                assert!(matches!(tools.hear("Pode guardar.", false, true), tools::Heard::Say(_)) && tools.memory().is_some());
            }
        }
    }

    /// Who only tells something gets an answer to it. It is looked at later, if Luna was called.
    #[test]
    fn what_is_only_told() {
        use crate::llm::tests::{delta, end, events, server};
        let args = json!({"fact": "Trabalha com pão", "subject": "user", "kind": "none"}).to_string();
        let call = json!({"tool_calls": [{"index": 0, "function": {"name": "remember", "arguments": args}}]});
        for follow_up in [false, true] {
            let talks = events(&[delta(json!({"content": "Que delícia!"})), end("stop")]);
            let (address, asked) = server(vec![events(&[delta(call.clone()), end("tool_calls")]), talks]);
            let memory = Memory::open(None, Rules::read(&Default::default()));
            let tools = Tools::new(tools::tests::Fake::default(), None, Some(memory));
            let talk = Mutex::new(Talk::new("", true));
            let heard = Heard::Ask { text: "Eu trabalho com pão.".into(), unsure: false, lost: false, follow_up };
            let said = super::ask((&address, heard::OPEN), &json!([]), &heard, &talk, &tools).unwrap();
            assert_eq!(said.as_deref(), Some("Que delícia!"));
            assert_eq!((tools.memory(), learn::waits(&talk, &tools)), (None, !follow_up));
            assert!(asked.join().unwrap()[1].contains("não pediu para guardar"));
        }
    }

    /// Told, closed, opened and asked; and then forgotten, by the conversation too.
    #[test]
    fn what_was_told_outlives_a_restart() {
        use crate::llm::tests::{delta, end, events, server};
        let folder = std::env::temp_dir().join(format!("luna_told_{}", std::process::id()));
        let args = json!({"fact": "Minha irmã se chama Clara Inventada", "subject": "people", "kind": "others"}).to_string();
        let call = json!({"tool_calls": [{"index": 0, "function": {"name": "remember", "arguments": args}}]});
        let text = |t: &str| events(&[delta(json!({"content": t})), end("stop")]);
        let (address, asked) =
            server(vec![events(&[delta(call), end("tool_calls")]), text("Clara Inventada."), text("Não sei.")]);
        let open = || {
            let memory = Memory::open(Some(folder.clone()), Rules::read(&Default::default()));
            (Mutex::new(Talk::new("", true)), Tools::new(tools::tests::Fake::default(), None, Some(memory)))
        };
        let heard = |text: &str| Heard::Ask { text: text.into(), unsure: false, lost: false, follow_up: false };
        let (mut talk, mut tools) = open();
        let ask = |text: &str, talk: &Mutex<Talk>, tools: &Tools| {
            super::ask((&address, heard::OPEN), &json!([]), &heard(text), talk, tools).unwrap().unwrap()
        };
        let said = ask("Lembra que a minha irmã se chama Clara Inventada.", &talk, &tools);
        assert_eq!(said, "Guardei: \"Minha irmã se chama Clara Inventada\".");
        (talk, tools) = open();
        assert_eq!(ask("Como é o nome da minha irmã?", &talk, &tools), "Clara Inventada.");
        let Next::Say(question) = settle(&heard("Esquece tudo."), &talk, &tools) else { panic!() };
        assert!(tools::is_question(&question));
        assert_eq!(
            settle(&heard("Pode esquecer."), &talk, &tools),
            Next::Say("Esqueci tudo o que tinha guardado sobre você.".into())
        );
        ask("E o nome dela?", &talk, &tools);
        let asked = asked.join().unwrap();
        assert!(asked[1].contains("[memória: Minha irmã se chama Clara Inventada]\\nComo é"));
        assert!(!asked[2].contains("Clara") && !asked[2].contains("Certo."), "{}", asked[2]);
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// The next request already has what was changed there, and nothing of what was said before of it.
    #[test]
    fn what_changes_in_the_window() {
        use crate::llm::tests::{delta, end, events, server};
        use luna_common::memory::{Fact, Store};
        let folder = std::env::temp_dir().join(format!("luna_changes_{}", std::process::id()));
        let text = |t: &str| events(&[delta(json!({"content": t})), end("stop")]);
        let (address, asked) = server(vec![text("Na Padaria Lagoa."), text("No Mercado Rio Claro."), text("Não sei.")]);
        let fact = |text: &str| Fact {
            subject: 0,
            mark: None,
            day: String::new(),
            text: text.into(),
            until: String::new(),
            before: None,
        };
        let (old, new) = (fact("Trabalho na Padaria Lagoa"), fact("Trabalho no Mercado Rio Claro"));
        let mut window = Store::open(Some(folder.clone()));
        window.change(|facts| facts.push(old.clone())).unwrap();
        let memory = Memory::open(Some(folder.clone()), Rules::read(&Default::default()));
        let tools = Tools::new(tools::tests::Fake::default(), None, Some(memory));
        let talk = Mutex::new(Talk::new("", true));
        let ask = || {
            let heard = Heard::Ask { text: "Onde eu trabalho?".into(), unsure: false, lost: false, follow_up: false };
            super::ask((&address, heard::OPEN), &json!([]), &heard, &talk, &tools).unwrap().unwrap()
        };
        ask();
        window.replace(&old, Some(new.clone())).unwrap();
        ask();
        window.replace(&new, None).unwrap();
        ask();
        let asked = asked.join().unwrap();
        assert!(asked[0].contains("Padaria"));
        assert!(asked[1].contains("Mercado") && !asked[1].contains("Padaria"), "{}", asked[1]);
        assert!(!asked[2].contains("Mercado"), "{}", asked[2]);
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// Whatever the model says of a song that it does not know, only the search knows.
    #[test]
    fn a_song_that_the_model_does_not_know() {
        use crate::llm::tests::{delta, end, events, server};
        let text = |t: &str| events(&[delta(json!({"content": t})), end("stop")]);
        let (address, asked) = server(vec![text("Não achei nada com esse nome."), text("Toco, sim!")]);
        let (talk, (tools, _)) = (Mutex::new(Talk::default()), with(&[]));
        let ask = |text: &str| {
            let heard = Heard::Ask { text: text.into(), unsure: true, lost: false, follow_up: true };
            super::ask((&address, heard::OPEN), &json!([]), &heard, &talk, &tools).unwrap().unwrap()
        };
        assert!(ask("Toca Broken Lantern.").contains("conecte o Spotify"));
        assert_eq!(ask("Toca violão?"), "Toco, sim!");
        drop(asked);
    }

    #[test]
    fn a_command_and_a_model() {
        use crate::llm::tests::{delta, end, events, server};
        let call =
            delta(json!({"tool_calls": [{"index": 0, "function": {"name": "datetime", "arguments": "{\"what\": \"date\"}"}}]}));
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
            ask((&address, heard::OPEN), &tools::list::all(&[], false), &heard, &talk, &with(&[]).0)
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
