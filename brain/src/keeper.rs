//! When the model is open. Not while a program is in full screen, nor after a long time with nobody calling: the GPU is of
//! whoever needs it. And again when somebody calls, or when it falls.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

use luna_common::{note, process, send};
use serde_json::Value;

use luna_common::llms::Llm;

use crate::llm::Address;
use crate::room::{self, Screen};
use crate::server::{How, Server, Wish};
use crate::tools::Tools;

/// What falls sooner than this would only fall again.
pub const LIVED: Duration = Duration::from_secs(20);
/// Before trying again, after it did not open.
const AGAIN: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Why {
    Missing,
    Failed,
    FullScreen,
    Unused,
}

enum State {
    Open(Server, &'static Llm),
    Closed(Why, Instant),
}

/// The state, as `decide` needs it.
enum Seen {
    Open,
    /// How long it had been open.
    Fell(Duration),
    /// And for how long.
    Closed(Why, Duration),
}

#[derive(Debug, PartialEq)]
enum Do {
    Nothing,
    Open,
    Close(Why),
}

/// `called`: somebody said "ei luna", or asked for something. `unused`: nobody did, for as long as the settings say.
fn decide(seen: Seen, full: bool, called: bool, unused: bool) -> Do {
    match seen {
        Seen::Closed(Why::Missing | Why::FullScreen, _) if full => Do::Nothing,
        _ if full => Do::Close(Why::FullScreen),
        Seen::Open if unused => Do::Close(Why::Unused),
        Seen::Fell(lived) if lived < LIVED => Do::Close(Why::Failed),
        Seen::Fell(_) => Do::Open,
        Seen::Closed(Why::FullScreen | Why::Unused, _) if called => Do::Open,
        Seen::Closed(Why::Failed, since) if called && since > AGAIN => Do::Open,
        _ => Do::Nothing,
    }
}

pub struct Keeper {
    state: State,
    wish: Wish,
    /// Those that did not open, or that fell soon: another one takes their place until the GPU is left free.
    broken: Vec<&'static str>,
    /// With nobody calling for this long, it closes.
    idle: Option<Duration>,
    /// The instructions and a first message.
    first: Vec<Value>,
    tools: Arc<Tools>,
    /// What the model knows of them.
    pub list: Value,
    screen: Screen,
    called: Instant,
    /// How many times in a row it had no answer.
    failures: u32,
    /// The process of the ear, or 0.
    ear: Arc<AtomicU32>,
}

impl Keeper {
    pub fn new(wish: Wish, idle: Option<Duration>, first: Vec<Value>, tools: Arc<Tools>, ear: Arc<AtomicU32>) -> Keeper {
        let (now, screen, list) = (Instant::now(), Screen::default(), tools.list());
        let state = State::Closed(Why::Unused, now);
        Keeper { state, wish, broken: Vec::new(), idle, first, tools, list, screen, called: now, failures: 0, ear }
    }

    /// Opens or closes it, if it is time to. To be asked every few seconds, and when somebody calls.
    pub fn look(&mut self, called: bool) -> Result<(), String> {
        if called {
            self.called = Instant::now();
        }
        let seen = match &mut self.state {
            State::Open(server, _) => {
                if server.fell() {
                    Seen::Fell(server.since.elapsed())
                } else {
                    Seen::Open
                }
            }
            State::Closed(why, since) => Seen::Closed(*why, since.elapsed()),
        };
        if let Seen::Fell(lived) = seen {
            note!("{} the model fell", process::now());
            if let State::Open(_, model) = &self.state
                && lived < LIVED
            {
                self.broken.push(model.name);
            }
        }
        let unused = self.idle.is_some_and(|idle| self.called.elapsed() > idle);
        match decide(seen, self.screen.full(), called, unused) {
            Do::Nothing => Ok(()),
            Do::Open => self.open(),
            Do::Close(why) => self.close(why),
        }
    }

    fn close(&mut self, why: Why) -> Result<(), String> {
        if why == Why::Unused {
            self.broken.clear();
        }
        note!("{} the model is closed: {why:?}", process::now());
        // the one that was open ends here
        self.state = State::Closed(why, Instant::now());
        send(match why {
            Why::Missing => "{\"model\": \"missing\"}",
            Why::Failed => "{\"model\": \"failed\"}",
            Why::FullScreen | Why::Unused => "{\"model\": \"closed\"}",
        })
    }

    fn open(&mut self) -> Result<(), String> {
        // what is still in it has to end first
        self.state = State::Closed(Why::Unused, Instant::now());
        self.failures = 0;
        // the ear is still opening, or already has its part
        let free = room::free_memory() + room::memory_of(self.ear.load(Relaxed));
        let Some((model, how)) = self.wish.choose(free, &self.broken) else {
            // another try, later
            let why = if self.broken.is_empty() { Why::Missing } else { Why::Failed };
            self.broken.clear();
            return self.close(why);
        };
        note!("{} opening {}, with {} GiB of memory", process::now(), model.title, free >> 30);
        send("{\"model\": \"loading\"}")?;
        // some programs may be new
        self.list = self.tools.list();
        match Server::open(model, &self.first, &self.list, || self.screen.full()) {
            Ok(Some(server)) => {
                self.state = State::Open(server, model);
                self.called = Instant::now();
                let (small, instead) = (how == How::LittleMemory, how == How::Instead);
                send(&format!("{{\"model\": \"ready\", \"small\": {small}, \"instead\": {instead}}}"))
            }
            Ok(None) => self.close(Why::FullScreen),
            Err(e) => {
                note!("{} the model did not open: {e}", process::now());
                self.broken.push(model.name);
                self.open()
            }
        }
    }

    /// Where it is, and which.
    pub fn model(&self) -> Result<(Address, &'static Llm), Why> {
        match &self.state {
            State::Open(server, model) => Ok((server.address.clone(), model)),
            State::Closed(why, _) => Err(*why),
        }
    }

    pub fn answered(&mut self) {
        (self.failures, self.called) = (0, Instant::now());
    }

    /// It had no answer: whether it fell, and another one may have.
    pub fn failed(&mut self) -> bool {
        // the connection ends a little before the process
        std::thread::sleep(Duration::from_millis(200));
        let State::Open(server, _) = &mut self.state else { return false };
        let fell = server.fell();
        self.failures += 1;
        if self.failures == 2 {
            note!("{} the model is stuck", process::now());
            server.end();
        }
        fell
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn when_it_opens_and_closes() {
        let s = Duration::from_secs;
        let closed = |why| Seen::Closed(why, s(5));
        for (what, seen, full, called, unused, then) in [
            ("in use", Seen::Open, false, false, false, Do::Nothing),
            ("a game", Seen::Open, true, false, false, Do::Close(Why::FullScreen)),
            ("nobody", Seen::Open, false, false, true, Do::Close(Why::Unused)),
            ("it fell", Seen::Fell(s(60)), false, false, false, Do::Open),
            ("it fell in a game", Seen::Fell(s(60)), true, false, false, Do::Close(Why::FullScreen)),
            ("it always falls", Seen::Fell(s(3)), false, true, false, Do::Close(Why::Failed)),
            ("still in the game", closed(Why::FullScreen), true, true, false, Do::Nothing),
            ("after the game", closed(Why::FullScreen), false, false, false, Do::Nothing),
            ("called after the game", closed(Why::FullScreen), false, true, false, Do::Open),
            ("called", closed(Why::Unused), false, true, false, Do::Open),
            ("called in a game", closed(Why::Unused), true, true, false, Do::Close(Why::FullScreen)),
            ("it has just failed", closed(Why::Failed), false, true, false, Do::Nothing),
            ("it failed before", Seen::Closed(Why::Failed, s(61)), false, true, false, Do::Open),
            ("not here", closed(Why::Missing), true, true, false, Do::Nothing),
            ("still not here", closed(Why::Missing), false, true, false, Do::Nothing),
        ] {
            assert_eq!(decide(seen, full, called, unused), then, "{what}");
        }
    }
}
