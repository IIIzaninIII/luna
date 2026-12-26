//! llama-server and its model: opening it, and seeing that it goes on.

use std::io::{BufRead, BufReader};
use std::net::{Ipv4Addr, TcpListener};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use luna_common::llms::{self, BEST, LLMS, Llm, SMALL};
use luna_common::settings::AUTO;
use luna_common::{files, process};
use serde_json::Value;

use crate::heard;
use crate::llm::{self, Address};

/// GiB that have to be free for the best one and the ear: it was measured with that, and there was nothing left.
const NEEDS: u64 = 12 << 30;
/// Without it, a reasoning cut in the middle spoils the answer.
const ENOUGH: &str = "\n\nEnough. Now I answer, calling the tool if one is needed.\n\n";
/// From the SSD, with nothing in memory yet: 30 GB.
const TO_LOAD: Duration = Duration::from_secs(300);

/// What the model is told when nobody called Luna.
pub fn open_ear(model: &Llm) -> &'static str {
    if model.name == SMALL.name { heard::OPEN_SMALL } else { heard::OPEN }
}

/// What settings.json says of it.
#[derive(Clone, Debug)]
pub struct Wish {
    /// A name of llms.rs, a file of the user, or "auto".
    pub name: String,
    /// The file, if it is one.
    pub own: Option<&'static Llm>,
    /// GiB that it may take of the memory, when nobody chose which.
    pub memory: f64,
}

/// Why this one is open.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum How {
    AsAsked,
    /// The best one is here, but there is little free memory.
    LittleMemory,
    /// The one that it should be is not here, or does not open.
    Instead,
}

impl Wish {
    /// The one to open now, of those that are here. `free`: the memory, with what the ear already has. `broken`: those that
    /// do not open.
    pub fn choose(&self, free: u64, broken: &[&str]) -> Option<(&'static Llm, How)> {
        let home = files::home();
        llms::llama(&home)?;
        self.of(|m| m.installed(&home), free, broken)
    }

    fn of(&self, here: impl Fn(&Llm) -> bool, free: u64, broken: &[&str]) -> Option<(&'static Llm, How)> {
        let (chosen, here) = (self.name != AUTO, |m: &Llm| here(m) && !broken.contains(&m.name));
        if let Some(model) = Llm::find(&self.name).or(self.own).filter(|m| here(m)) {
            return Some((model, How::AsAsked));
        }
        let how = if chosen || !broken.is_empty() { How::Instead } else { How::AsAsked };
        let others = || LLMS.iter().filter(|m| here(m));
        let first = others().next()?;
        if first.name != BEST.name || !others().any(|m| m.name == SMALL.name) || first.memory as f64 <= self.memory && free >= NEEDS {
            return Some((first, how));
        }
        // it is what the user asked for, if it is the limit that says so
        let little = !chosen && first.memory as f64 <= self.memory;
        Some((SMALL, if little { How::LittleMemory } else { how }))
    }
}

pub struct Server {
    child: Child,
    pub address: Address,
    pub since: Instant,
}

impl Server {
    /// `first`: the instructions and a first message, which are read before anybody asks for anything. `give_up` is asked
    /// all the time while it loads: Ok(None) if it said so.
    pub fn open(
        model: &'static Llm,
        first: &[Value],
        tools: &Value,
        mut give_up: impl FnMut() -> bool,
    ) -> Result<Option<Server>, String> {
        let program = llms::llama(&files::home()).ok_or("llama-server.exe is not here")?;
        let start = Instant::now();
        // free now, and most likely still free when it opens
        let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
        let key = windows::core::GUID::new().map_err(|e| e.to_string())?;
        let address = Address { port, key: format!("{key:?}"), template: model.template };
        let mut command = Command::new(&program);
        command
            .arg("-m")
            .arg(model.path(&files::home()))
            .args(["--host", "127.0.0.1", "--port", &port.to_string(), "-c", "8192", "-np", "1", "--cache-ram", "1024"])
            .args(["--no-ui", "--no-slots", "--offline", "-lv", "2"])
            .args(model.args)
            // not in the command line, which any program can read
            .env("LLAMA_API_KEY", &address.key)
            .env("LLAMA_ARG_THINK_BUDGET_MESSAGE", ENOUGH)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = process::spawn(&mut command).map_err(|e| format!("{}: {e}", program.display()))?;
        let last = Arc::new(Mutex::new(String::new()));
        let (from, keep) = (child.stderr.take().unwrap(), last.clone());
        // all of it is read, or it would stop when the pipe is full. The last line says why it did not open
        std::thread::spawn(move || {
            for line in BufReader::new(from).lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()) {
                *keep.lock().unwrap() = line;
            }
        });
        let mut server = Server { child, address, since: start };
        while !llm::ready(&server.address) {
            if let Ok(Some(status)) = server.child.try_wait() {
                std::thread::sleep(Duration::from_millis(100)); // for its last line to be read
                return Err(format!("llama-server ended ({status}): {}", last.lock().unwrap()));
            }
            if give_up() {
                return Ok(None);
            }
            if start.elapsed() > TO_LOAD {
                return Err(format!("the model did not load in {} s", TO_LOAD.as_secs()));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        llm::warm_up(&server.address, first, tools)?;
        luna_common::note!("{} {} loaded in {:.1} s", process::now(), model.name, start.elapsed().as_secs_f64());
        server.since = Instant::now();
        Ok(Some(server))
    }

    pub fn end(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    pub fn fell(&mut self) -> bool {
        !matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn which_one_opens() {
        const FILE: &str = "C:\\models\\one.gguf";
        let (best, small, other) = (BEST.name, SMALL.name, LLMS[4].name);
        let wish = |name: &str, memory: f64| Wish { name: name.into(), own: Llm::own(name), memory };
        let (auto, all) = (|| wish(AUTO, 14.0), [best, small, other]);
        for (what, wish, here, gib, broken, then) in [
            ("room for the best", auto(), &all[..], 12, &[][..], Some((best, How::AsAsked))),
            ("little memory", auto(), &all, 11, &[], Some((small, How::LittleMemory))),
            ("less than it needs, by the user", wish(AUTO, 6.0), &all, 30, &[], Some((small, How::AsAsked))),
            ("only the best", auto(), &all[..1], 3, &[], Some((best, How::AsAsked))),
            ("only the small", auto(), &all[1..2], 30, &[], Some((small, How::AsAsked))),
            ("only another", auto(), &all[2..], 30, &[], Some((other, How::AsAsked))),
            ("none", auto(), &[], 30, &[], None),
            ("chosen", wish(other, 1.0), &all, 3, &[], Some((other, How::AsAsked))),
            ("chosen, and it does not open", wish(other, 14.0), &all, 30, &[other], Some((best, How::Instead))),
            ("the best does not open", wish(best, 14.0), &all, 30, &[best], Some((small, How::Instead))),
            ("chosen, and not here", wish(other, 14.0), &all[..2], 5, &[], Some((small, How::Instead))),
            ("the best does not open, by itself", auto(), &all, 30, &[best], Some((small, How::Instead))),
            ("neither", auto(), &all[..2], 30, &[best, small], None),
            ("alone, and it does not open", wish(other, 14.0), &all[2..], 30, &[other], None),
            ("a file of the user", wish(FILE, 1.0), &[best, FILE], 3, &[], Some((FILE, How::AsAsked))),
            ("it does not open", wish(FILE, 14.0), &[best, FILE], 30, &[FILE], Some((best, How::Instead))),
            ("it is not there anymore", wish(FILE, 14.0), &all, 30, &[], Some((best, How::Instead))),
            ("a name that is none of them", wish("x", 14.0), &all, 30, &[], Some((best, How::Instead))),
        ] {
            let found = wish.of(|m| here.contains(&m.name), gib << 30, broken).map(|(m, how)| (m.name, how));
            assert_eq!(found, then, "{what}");
        }
    }
}
