//! llama-server, open while the brain is.

use std::io::{BufRead, BufReader};
use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use luna_common::{files, process};
use serde_json::Value;

use crate::llm::{self, Address};

struct Model {
    /// Its folder in models/llm/.
    name: &'static str,
    file: &'static str,
    args: &'static [&'static str],
}

/// What did best in `brain_bench/`, and as it did: little reasoning, and the part of the file that guesses the next words,
/// for speed. Its reasoning there never got to 200 tokens: the limit is for the day it does not stop.
const MODEL: Model = Model {
    name: "qwen4-35b",
    file: "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
    args: &["--reasoning-effort", "low", "--spec-type", "draft-mtp", "--reasoning-budget", "400"],
};
/// Without it, a reasoning cut in the middle spoils the answer.
const ENOUGH: &str = "\n\nEnough. Now I answer, calling the tool if one is needed.\n\n";
/// From the SSD, with nothing in memory yet: 30 GB.
const TO_LOAD: Duration = Duration::from_secs(300);

pub struct Server {
    child: Child,
    pub address: Address,
}

impl Server {
    /// llama-server and the model, if both are here.
    pub fn installed() -> Option<(PathBuf, PathBuf)> {
        let program = files::part_file("brain/brain_bench", "llama/llama-server.exe");
        let model = files::home().join("models/llm").join(MODEL.name).join(MODEL.file);
        (program.is_file() && model.is_file()).then_some((program, model))
    }

    /// `first`: the instructions and a first message, which are read before anybody asks for anything.
    pub fn open(first: &[Value], tools: &Value) -> Result<Server, String> {
        let (program, model) = Self::installed().ok_or("not installed")?;
        let start = Instant::now();
        // free now, and most likely still free when it opens
        let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
        let key = windows::core::GUID::new().map_err(|e| e.to_string())?;
        let address = Address { port, key: format!("{key:?}") };
        let mut command = Command::new(&program);
        command
            .arg("-m")
            .arg(&model)
            .args(["--host", "127.0.0.1", "--port", &port.to_string(), "-c", "8192", "-np", "1", "--cache-ram", "1024"])
            .args(["--no-ui", "--no-slots", "--offline", "-lv", "2"])
            .args(MODEL.args)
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
        let mut server = Server { child, address };
        while !llm::ready(&server.address) {
            if let Ok(Some(status)) = server.child.try_wait() {
                std::thread::sleep(Duration::from_millis(100)); // for its last line to be read
                return Err(format!("llama-server ended ({status}): {}", last.lock().unwrap()));
            }
            if start.elapsed() > TO_LOAD {
                return Err(format!("the model did not load in {} s", TO_LOAD.as_secs()));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        llm::warm_up(&server.address, first, tools)?;
        luna_common::note!("{} {} loaded in {:.1} s", process::now(), MODEL.name, start.elapsed().as_secs_f64());
        Ok(server)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
