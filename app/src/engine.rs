//! What is open behind the window, luna_brain (which opens luna_engine) or luna_engine alone: starting it, ending it and
//! understanding its lines.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::win;

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Status {
    #[default]
    Stopped,
    Loading,
    Listening,
    /// After an answer: for some seconds, "ei luna" is not needed.
    FollowUp,
    /// After "ei luna".
    Hearing,
    /// The command ended, and its text is on the way.
    Writing,
    /// The text is with the language model.
    Thinking,
    NoMicrophone,
    AlreadyRunning,
    /// The engine ended by itself, and why.
    Failed(String),
}

/// What Luna remembered with nobody asking her to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kept {
    New,
    Corrected,
    Undone,
}

/// A command, and what it said or, without the text, how long it was; or an answer of Luna.
#[derive(Debug, PartialEq)]
pub struct Entry {
    pub time: String,
    pub text: Result<String, f64>,
    pub doubtful: bool,
    pub answer: bool,
    /// Said with no "ei luna", and whether Luna took it for the TV, or for somebody else's.
    pub follow_up: bool,
    pub ignored: bool,
    /// The text is of the memory.
    pub kept: Option<Kept>,
}

impl Entry {
    fn new(text: Result<String, f64>) -> Self {
        Entry { time: win::now(), text, doubtful: false, answer: false, follow_up: false, ignored: false, kept: None }
    }
}

/// The language model, which takes some seconds to open: without it, Luna only knows a few sentences.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Model {
    /// It was not told, or it is ready.
    #[default]
    Fine,
    Loading,
    /// The one for when there is little memory, which takes longer to answer.
    Small,
    /// The one that it should be did not open.
    Instead,
    /// To leave the GPU free. It opens again when somebody calls.
    Closed,
    Missing,
    Failed,
}

/// What the lines of the engine and of the brain say.
#[derive(Default)]
pub struct Heard {
    pub status: Status,
    pub model: Model,
    pub microphone: String,
    /// Nothing but zeros comes from the microphone.
    pub mute: bool,
    /// The alarm of a timer or of a reminder, that nobody stopped yet.
    pub alarm: bool,
    pub entries: VecDeque<Entry>,
    /// The pieces of a long speech so far.
    pub partial: String,
    /// What the engine writes for people, as it is.
    pub log: VecDeque<String>,
    with_text: bool,
    error: Option<String>,
}

const KEEP: usize = 200;

fn push<T>(list: &mut VecDeque<T>, item: T) {
    if list.len() == KEEP {
        list.pop_front();
    }
    list.push_back(item);
}

impl Heard {
    /// A line of stdout: JSON.
    pub fn out(&mut self, line: &str) {
        let Ok(v) = serde_json::from_str::<Value>(line) else { return };
        let is = |key: &str| v[key] == true;
        if is("det") || is("speech_start") {
            (self.status, self.mute) = (Status::Hearing, false);
        } else if is("command") {
            // a command with no speech has no audio, and no text comes
            let seconds = v["dur_s"].as_f64();
            self.status = if self.with_text && seconds.is_some() { Status::Writing } else { Status::Listening };
            if let (false, Some(s)) = (self.with_text, seconds) {
                push(&mut self.entries, Entry::new(Err(s)));
            }
            if seconds.is_none() {
                self.partial.clear();
            }
        } else if is("transcript") {
            let text = v["full_text"].as_str().or(v["text"].as_str()).unwrap_or_default();
            if is("final") {
                let text = if text.is_empty() { v["error"].as_str().unwrap_or_default() } else { text };
                let (doubtful, follow_up) = (is("doubtful"), is("follow_up"));
                push(&mut self.entries, Entry { doubtful, follow_up, ..Entry::new(Ok(text.into())) });
                self.partial.clear();
                if self.status == Status::Writing {
                    self.status = Status::Listening;
                }
            } else if !text.is_empty() {
                self.partial += if self.partial.is_empty() { "" } else { " " };
                self.partial += text;
            }
        } else if is("thinking") {
            // unless somebody is already speaking again
            if self.status == Status::Listening {
                self.status = Status::Thinking;
            }
        } else if v["thinking"] == false {
            self.thought();
            if let Some(e) = self.entries.iter_mut().rev().find(|e| e.follow_up && !e.ignored) {
                e.ignored = true;
            }
        } else if is("follow_up_open") {
            if self.status == Status::Listening {
                self.status = Status::FollowUp;
            }
        } else if let Some(model) = v["model"].as_str() {
            self.model = match model {
                "loading" => Model::Loading,
                "missing" => Model::Missing,
                "failed" => Model::Failed,
                "closed" => Model::Closed,
                _ if is("small") => Model::Small,
                _ if is("instead") => Model::Instead,
                _ => Model::Fine,
            };
        } else if v["ear"] == "loading" {
            // it fell, and the line of the microphone will tell that it is back
            self.status = Status::Loading;
            self.partial.clear();
        } else if let Some(alarm) = v["alarm"].as_bool() {
            self.alarm = alarm;
        } else if is("kept") {
            let text = v["text"].as_str().unwrap_or_default();
            let kept = Some(if is("corrected") { Kept::Corrected } else { Kept::New });
            push(&mut self.entries, Entry { kept, ..Entry::new(Ok(text.into())) });
        } else if is("answer") {
            self.thought();
            let text = v["text"].as_str().unwrap_or_default();
            push(&mut self.entries, Entry { answer: true, ..Entry::new(Ok(text.into())) });
        }
    }

    fn thought(&mut self) {
        if self.status == Status::Thinking {
            self.status = Status::Listening;
        }
    }

    /// A line of stderr: some of them say how the microphone is.
    pub fn err(&mut self, line: &str) {
        push(&mut self.log, line.into());
        // most of them start with the date and the time
        let dated = line.len() > 20 && line.as_bytes()[..4].iter().all(u8::is_ascii_digit) && line.is_char_boundary(20);
        let text = if dated { &line[20..] } else { line };
        if let Some(name) = text.strip_prefix("listening: ") {
            self.microphone = name.rsplit_once(" (").map_or(name, |(name, _)| name).into();
            (self.status, self.mute) = (Status::Listening, false);
        } else if ["microphone unavailable", "capture error", "no audio for 5 s"].iter().any(|s| text.starts_with(s)) {
            self.status = Status::NoMicrophone;
        } else if text.starts_with("only digital silence") {
            self.mute = true;
        } else if let Some(e) = text.strip_prefix("error: ") {
            self.error = Some(e.into());
        }
    }

    fn end(&mut self, program: &str, code: Option<i32>) {
        self.partial.clear();
        (self.model, self.alarm) = (Model::Fine, false);
        self.status = match self.error.take() {
            Some(e) if e.contains("is already running") => Status::AlreadyRunning,
            Some(e) => Status::Failed(e),
            None => Status::Failed(format!("{program}: {:#x}", code.unwrap_or_default())),
        };
    }
}

enum Line {
    Out(String),
    Err(String),
}

struct Running {
    /// Its name, with no extension.
    program: String,
    child: Child,
    orders: Option<ChildStdin>,
    lines: Receiver<Line>,
}

#[derive(Default)]
pub struct Engine {
    running: Option<Running>,
    pub heard: Heard,
}

fn read(from: impl Read + Send + 'static, kind: fn(String) -> Line, to: Sender<Line>, repaint: impl Fn() + Send + 'static) {
    std::thread::spawn(move || {
        let mut from = BufReader::new(from);
        let mut bytes = Vec::new();
        while from.read_until(b'\n', &mut bytes).is_ok_and(|n| n > 0) {
            let line = String::from_utf8_lossy(&bytes).trim_end().to_string();
            bytes.clear();
            if to.send(kind(line)).is_err() {
                break;
            }
            repaint();
        }
        drop(to);
        repaint(); // the end is something to show too
    });
}

impl Engine {
    pub fn start(&mut self, program: &Path, home: &Path, args: &[&str], repaint: impl Fn() + Clone + Send + 'static) {
        self.stop();
        self.heard.with_text = args.contains(&"--text");
        self.heard.error = None;
        let mut command = Command::new(program);
        command.args(args).current_dir(home).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = match win::spawn(&mut command) {
            Ok(child) => child,
            Err(e) => return self.heard.status = Status::Failed(format!("{}: {e}", program.display())),
        };
        let (send, lines) = channel();
        read(child.stdout.take().unwrap(), Line::Out, send.clone(), repaint.clone());
        read(child.stderr.take().unwrap(), Line::Err, send, repaint);
        self.heard.status = Status::Loading;
        let program = program.file_stem().unwrap_or_default().to_string_lossy().into();
        let orders = child.stdin.take();
        self.running = Some(Running { program, child, orders, lines });
    }

    /// Stops the alarm.
    pub fn quiet(&mut self) {
        if let Some(orders) = self.running.as_mut().and_then(|r| r.orders.as_mut()) {
            // an error: it ended, and the alarm with it
            let _ = orders.write_all(b"quiet\n");
        }
    }

    pub fn stop(&mut self) {
        if let Some(mut r) = self.running.take() {
            let _ = r.child.kill();
            let _ = r.child.wait();
            // what luna_brain opened ends just after it, and only then may it open again: there is only one microphone for
            // the engine, and one GPU for the model. They have the same stderr, which ends with the last of them
            let limit = Instant::now() + Duration::from_secs(5);
            while r.lines.recv_timeout(limit.saturating_duration_since(Instant::now())).is_ok() {}
        }
        (self.heard.status, self.heard.mute, self.heard.model) = (Status::Stopped, false, Model::Fine);
        self.heard.partial.clear();
        self.heard.alarm = false;
    }

    pub fn on(&self) -> bool {
        self.running.is_some()
    }

    /// Takes the lines that came.
    pub fn update(&mut self) {
        while let Some(r) = &mut self.running {
            match r.lines.try_recv() {
                Ok(Line::Out(line)) => self.heard.out(&line),
                Ok(Line::Err(line)) => self.heard.err(&line),
                Err(TryRecvError::Empty) => return,
                // both were read to the end: it ended
                Err(TryRecvError::Disconnected) => {
                    let code = r.child.wait().ok().and_then(|s| s.code());
                    let program = std::mem::take(&mut r.program);
                    self.running = None;
                    self.heard.end(&program, code);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(with_text: bool) -> Heard {
        Heard { with_text, status: Status::Loading, ..Default::default() }
    }

    #[test]
    fn a_command_from_the_microphone_to_the_text() {
        let mut h = heard(true);
        h.err("2026-12-24 11:44:34 model C:\\é\\ei_luna_r2.onnx loaded; threshold 0.45");
        assert_eq!(h.status, Status::Loading);
        h.err("2026-12-24 11:44:35 listening: Microfone (A50 Mic) (48000 Hz, 1 channel(s))");
        assert_eq!((&h.status, h.microphone.as_str()), (&Status::Listening, "Microfone (A50 Mic)"));
        h.out(r#"{"det": true, "pos": 103680, "score": 0.45}"#);
        assert_eq!(h.status, Status::Hearing);
        h.out(r#"{"transcript": true, "final": false, "part": 1, "text": "Era uma"}"#);
        h.out(r#"{"transcript": true, "final": false, "part": 2, "error": "x"}"#);
        h.out(r#"{"transcript": true, "final": false, "part": 3, "text": "vez"}"#);
        assert_eq!((&h.status, h.partial.as_str()), (&Status::Hearing, "Era uma vez"));
        h.out(r#"{"command": true, "part": 4, "dur_s": 1.0, "reason": "turn", "wav": null}"#);
        assert_eq!(h.status, Status::Writing);
        h.out(r#"{"transcript": true, "final": true, "part": 4, "text": "fim", "full_text": "Era uma vez\u00e9 fim", "doubtful": true}"#);
        assert_eq!((&h.status, h.partial.as_str()), (&Status::Listening, ""));
        h.out(r#"{"answer": true, "text": "N\u00e3o entendi."}"#);
        let said: Vec<_> = h.entries.iter().map(|e| (e.text.clone().unwrap(), e.doubtful, e.answer)).collect();
        assert_eq!(said, [("Era uma vezé fim".into(), true, false), ("Não entendi.".into(), false, true)]);
    }

    #[test]
    fn what_was_kept_alone() {
        let mut h = heard(true);
        h.err("2026-12-24 11:44:35 listening: Microfone (48000 Hz, 1 channel(s))");
        h.out(r#"{"kept": true, "corrected": false, "text": "Gosto de samba"}"#);
        h.out(r#"{"kept": true, "corrected": true, "text": "Moro longe"}"#);
        let kept: Vec<_> = h.entries.iter().map(|e| (e.text.clone().unwrap(), e.kept.unwrap(), e.answer)).collect();
        assert_eq!(kept, [("Gosto de samba".into(), Kept::New, false), ("Moro longe".into(), Kept::Corrected, false)]);
        assert_eq!(h.status, Status::Listening);
    }

    #[test]
    fn while_the_model_thinks() {
        let mut h = heard(true);
        h.out(r#"{"model": "loading"}"#);
        assert_eq!(h.model, Model::Loading);
        h.out(r#"{"model": "ready"}"#);
        assert_eq!(h.model, Model::Fine);
        h.out(r#"{"model": "closed"}"#);
        assert_eq!(h.model, Model::Closed);
        h.out(r#"{"model": "ready", "small": true}"#);
        assert_eq!(h.model, Model::Small);
        h.status = Status::Listening;
        for end in [r#"{"answer": true, "text": "Oi!"}"#, r#"{"thinking": false}"#] {
            h.out(r#"{"thinking": true}"#);
            assert_eq!(h.status, Status::Thinking);
            h.out(end);
            assert_eq!(h.status, Status::Listening);
        }
        assert_eq!(h.entries.len(), 1);
        // the answer comes when somebody is already asking for something else
        h.out(r#"{"thinking": true}"#);
        h.out(r#"{"det": true, "pos": 1, "score": 0.5}"#);
        h.out(r#"{"answer": true, "text": "Oi!"}"#);
        assert_eq!(h.status, Status::Hearing);
    }

    #[test]
    fn an_alarm() {
        let mut h = heard(true);
        h.out(r#"{"answer": true, "text": "Acabou o timer de 1 minuto."}"#);
        h.out(r#"{"alarm": true}"#);
        assert!(h.alarm && h.entries.len() == 1);
        h.out(r#"{"alarm": false}"#);
        assert!(!h.alarm);
        h.out(r#"{"alarm": true}"#);
        h.end("luna_brain", Some(1));
        assert!(!h.alarm);
        // what is said to stop it is what the brain reads
        let mut e = Engine::default();
        e.start(&win::system32("findstr.exe"), &std::env::temp_dir(), &["/n", "quiet"], || {});
        e.quiet();
        let mut r = e.running.take().unwrap();
        drop(r.orders.take());
        assert!(matches!(r.lines.recv_timeout(Duration::from_secs(5)), Ok(Line::Out(line)) if line == "1:quiet"));
        let _ = r.child.wait();
    }

    #[test]
    fn what_comes_after_an_answer() {
        let mut h = heard(true);
        h.status = Status::Listening;
        let said = r#"{"transcript": true, "final": true, "part": 1, "follow_up": true, "text": "Mais um pouco."}"#;
        for (end, ignored) in [(r#"{"answer": true, "text": "Pronto."}"#, false), (r#"{"thinking": false}"#, true)] {
            h.out(r#"{"follow_up_open": true, "t": 7.5}"#);
            assert_eq!(h.status, Status::FollowUp);
            h.out(r#"{"speech_start": true, "t": 8.0}"#);
            assert_eq!(h.status, Status::Hearing);
            h.out(r#"{"command": true, "part": 1, "dur_s": 1.0, "reason": "turn", "follow_up": true, "wav": null}"#);
            h.out(said);
            h.out(r#"{"thinking": true}"#);
            h.out(end);
            assert_eq!(h.status, Status::Listening);
            assert_eq!(h.entries.iter().rev().find(|e| !e.answer).unwrap().ignored, ignored);
        }
        // nobody says anything
        h.out(r#"{"follow_up_open": true, "t": 9.5}"#);
        h.out(r#"{"command": true, "reason": "no_speech", "trigger_s": 9.5}"#);
        assert_eq!(h.status, Status::Listening);
        // somebody has already called again
        h.out(r#"{"det": true, "pos": 1, "score": 0.5}"#);
        h.out(r#"{"follow_up_open": true, "t": 9.5}"#);
        assert_eq!(h.status, Status::Hearing);
        // the answer to a command that is not one of these
        h.out(&said.replace(", \"follow_up\": true", ""));
        h.out(r#"{"thinking": false}"#);
        assert!(!h.entries.back().unwrap().ignored);
    }

    #[test]
    fn a_command_with_no_text_to_come() {
        let mut h = heard(true);
        h.out(r#"{"det": true, "pos": 1, "score": 0.5}"#);
        h.out(r#"{"command": true, "part": 1, "reason": "no_speech", "wav": null}"#);
        assert!(h.status == Status::Listening && h.entries.is_empty());
        let mut h = heard(false);
        h.out(r#"{"command": true, "part": 1, "dur_s": 2.5, "reason": "turn", "wav": "a.wav"}"#);
        assert!(h.status == Status::Listening && h.entries[0].text == Err(2.5));
    }

    #[test]
    fn the_microphone_and_the_end() {
        let mut h = heard(true);
        h.err("2026-12-24 11:44:34 microphone unavailable: no microphone with \"x\" in its name; retrying in 5 s");
        assert_eq!(h.status, Status::NoMicrophone);
        h.err("2026-12-24 11:44:34 only digital silence from x for 10 min: normal");
        assert!(h.mute);
        h.out(r#"{"ear": "loading"}"#);
        assert_eq!(h.status, Status::Loading);
        h.err("2026-12-24 11:44:35 listening: Microfone (A50 Mic) (48000 Hz, 1 channel(s))");
        assert!(h.status == Status::Listening && !h.mute);
        h.err("error: luna_engine --mic --command (or --text) is already running, and both would do every command");
        h.end("luna_brain", Some(1));
        assert_eq!(h.status, Status::AlreadyRunning);
        h.end("luna_brain", Some(-1073741515));
        assert_eq!(h.status, Status::Failed("luna_brain: 0xc0000135".into()));
        (0..300).for_each(|i| h.err(&i.to_string()));
        assert_eq!((h.log.len(), h.log.back().unwrap().as_str()), (KEEP, "299"));
    }

    #[test]
    fn a_program_that_ends_or_is_not_there() {
        let (mut e, here) = (Engine::default(), std::env::temp_dir());
        e.start(&win::system32("cmd.exe"), &here, &["/c", "echo error: no 1>&2"], || {});
        assert!(e.on() && e.heard.status == Status::Loading);
        for _ in 0..500 {
            e.update();
            std::thread::sleep(Duration::from_millis(10));
            if !e.on() {
                break;
            }
        }
        assert_eq!(e.heard.status, Status::Failed("no".into()));
        e.start(Path::new("no such.exe"), &here, &[], || {});
        assert!(!e.on() && matches!(e.heard.status, Status::Failed(_)));
        e.start(&win::system32("cmd.exe"), &here, &["/c", "pause"], || {});
        e.stop();
        assert!(!e.on() && e.heard.status == Status::Stopped);
    }
}
