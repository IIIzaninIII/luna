//! llama-server and its model: opening it, and seeing that it goes on.

use std::io::{BufRead, BufReader};
use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use luna_common::{files, process};
use serde_json::Value;

use crate::heard;
use crate::llm::{self, Address};

#[derive(Debug)]
pub struct Model {
    /// Its folder in models/llm/.
    pub name: &'static str,
    file: &'static str,
    args: &'static [&'static str],
    /// What it is told when nobody called Luna.
    pub open: &'static str,
}

/// What did best in `brain_bench/`, and as it did: little reasoning, and the part of the file that guesses the next words,
/// for speed. Its reasoning there never got to 200 tokens: the limit is for the day it does not stop.
pub const BEST: Model = Model {
    name: "qwen4-35b",
    file: "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
    args: &["--reasoning-effort", "low", "--spec-type", "draft-mtp", "--reasoning-budget", "400"],
    open: heard::OPEN,
};
/// Almost as good and slower, all on the GPU: 0.8 GiB of memory, and not 8.
pub const SMALL: Model = Model {
    name: "gemma-4-12b",
    file: "gemma-4-12b-it-qat-q4_0.gguf",
    args: &["--reasoning-budget", "200"],
    open: heard::OPEN_SMALL,
};
/// What has to be free for the best one and the ear: it was measured with that, and there was nothing left.
const NEEDS: u64 = 12 << 30;
/// Without it, a reasoning cut in the middle spoils the answer.
const ENOUGH: &str = "\n\nEnough. Now I answer, calling the tool if one is needed.\n\n";
/// From the SSD, with nothing in memory yet: 30 GB.
const TO_LOAD: Duration = Duration::from_secs(300);

fn program() -> PathBuf {
    files::part_file("brain/brain_bench", "llama/llama-server.exe")
}

impl Model {
    fn path(&self) -> PathBuf {
        files::home().join("models/llm").join(self.name).join(self.file)
    }

    /// The one to open now, of those that are here. `free`: the memory, with what the ear already has.
    pub fn choose(free: u64) -> Option<&'static Model> {
        let here = |m: &Model| program().is_file() && m.path().is_file();
        Self::of(here(&BEST), here(&SMALL), free)
    }

    fn of(best: bool, small: bool, free: u64) -> Option<&'static Model> {
        match (best, small) {
            (true, true) => Some(if free >= NEEDS { &BEST } else { &SMALL }),
            (true, false) => Some(&BEST),
            (false, true) => Some(&SMALL),
            (false, false) => None,
        }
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
        model: &'static Model,
        first: &[Value],
        tools: &Value,
        mut give_up: impl FnMut() -> bool,
    ) -> Result<Option<Server>, String> {
        let program = program();
        let start = Instant::now();
        // free now, and most likely still free when it opens
        let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
        let key = windows::core::GUID::new().map_err(|e| e.to_string())?;
        let address = Address { port, key: format!("{key:?}") };
        let mut command = Command::new(&program);
        command
            .arg("-m")
            .arg(model.path())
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
    fn with_little_memory_the_small_one() {
        let name = |best, small, gib: u64| Model::of(best, small, gib << 30).map(|m| m.name);
        assert_eq!([name(true, true, 12), name(true, true, 11)], [Some(BEST.name), Some(SMALL.name)]);
        // with only one of them, that one
        assert_eq!([name(true, false, 3), name(false, true, 30), name(false, false, 30)], [Some(BEST.name), Some(SMALL.name), None]);
    }
}
