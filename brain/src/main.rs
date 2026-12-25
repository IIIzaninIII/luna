//! luna_brain — opens `luna_engine`, which listens, understands what was said, does it and answers.
//!
//!   luna_brain                              the microphone, as in `luna_engine --mic --text`
//!   luna_brain [the options of luna_engine] the same, with them (without --text there is nothing to understand)
//!   luna_brain --version
//!
//! The lines of the engine go on to stdout as they came, and after them those of the brain:
//! `{"answer": true, "text": "São 14h32."}`. In stderr are the messages of both.

mod heard;
mod shortcut;
mod tools;

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::Instant;

use luna_common::{json, note, process, send};

use heard::{Ear, Heard};

/// What to say to it, doing what was asked.
fn answer(heard: &Heard) -> Option<String> {
    let text = match heard {
        Heard::Ignore => return None,
        Heard::Repeat => return Some("Não entendi. Pode repetir?".into()),
        // what is missing could change all of it
        Heard::Ask { lost: true, .. } => return Some("Perdi um pedaço do que você disse. Pode repetir?".into()),
        Heard::Ask { text, .. } => text,
    };
    // `unsure` stops nothing here: a whole sentence of the shortcut is hardly a mistake, and all it does can be undone
    let Some(call) = shortcut::find(text) else { return Some(tools::UNKNOWN.into()) };
    let start = Instant::now();
    let result = tools::call(call.tool, &call.args);
    // never what was said
    let how = result.as_ref().err().map(|e| format!(" failed: {e}")).unwrap_or_default();
    note!("{} {}{how} ({} ms)", process::now(), call.tool, start.elapsed().as_millis());
    Some(result.unwrap_or_else(|_| tools::failed(call.tool).into()))
}

/// The code the engine ended with.
fn run(mut args: Vec<String>) -> Result<i32, String> {
    if args.is_empty() {
        args = ["--mic", "--text"].map(String::from).to_vec();
    }
    let program = std::env::current_exe().unwrap_or_default().with_file_name("luna_engine.exe");
    let mut command = Command::new(&program);
    // its messages go straight to stderr
    command.args(args).stdin(Stdio::null()).stdout(Stdio::piped());
    let mut engine = process::spawn(&mut command).map_err(|e| format!("{}: {e}", program.display()))?;
    let mut ear = Ear::default();
    for line in BufReader::new(engine.stdout.take().unwrap()).lines() {
        let line = line.map_err(|e| format!("luna_engine: {e}"))?;
        send(&line)?;
        if let Some(text) = ear.line(&line).as_ref().and_then(answer) {
            send(&format!("{{\"answer\": true, \"text\": {}}}", json::text(&text)))?;
        }
    }
    let end = engine.wait().map_err(|e| format!("luna_engine: {e}"))?;
    Ok(end.code().unwrap_or(1))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["--version"] {
        return println!("luna_brain {}", env!("CARGO_PKG_VERSION"));
    }
    match run(args) {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            note!("error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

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
                c[0] == call.tool
                    && args.iter().all(|(k, allowed)| is(call.args.get(k), allowed))
                    && call.args.as_object().unwrap().keys().all(|k| args.contains_key(k))
            };
            let calls = |e: &Value| e["calls"].as_array().is_some_and(|c| c.len() == 1 && right(&c[0]));
            assert!(case["expect"].as_array().unwrap().iter().any(calls), "{id}: {call:?}");
            known += 1;
        }
        assert!(known >= 20 && settled == 4, "{known} {settled}");
    }

    #[test]
    fn what_is_not_done_is_told() {
        let ask = |text: &str, lost| answer(&Heard::Ask { text: text.into(), unsure: false, lost }).unwrap();
        assert!(ask("Que horas são?", false).contains('h'));
        assert!(ask("Que horas são?", true).starts_with("Perdi"));
        // one that the shortcut does not know, and one with a tool that is not here yet
        assert_eq!([ask("Conta uma história.", false), ask("Pausa a música.", false)], [tools::UNKNOWN; 2]);
        assert!(answer(&Heard::Repeat).is_some() && answer(&Heard::Ignore).is_none());
    }
}
