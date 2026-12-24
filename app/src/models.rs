//! The speech models: which ones there are, whether they are here, and downloading them, as install.ps1 does.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, channel};
use std::sync::Arc;
use std::time::Duration;

use crate::win;

const SOURCE: &str = "https://huggingface.co/altunenes/parakeet-rs/resolve/6dc29320cd91b7f89552bd27cf2042faebc65f70";

pub struct Model {
    pub name: &'static str,
    folder: &'static str,
    /// Name, size and SHA-256. A test compares them with install.ps1.
    files: [(&'static str, u64, &'static str); 5],
}

pub const MODELS: [Model; 2] = [
    Model {
        name: "cohere-2b-int8",
        folder: "cohere-transcribe-2.0",
        files: [
            ("encoder_model_quantized.onnx", 7_600_703, "17f172ba1be8be8bb6f28a0ec892fdcd0c12703eef9fc73a7928cde8aca21150"),
            ("encoder_model_quantized.onnx.data", 2_905_942_016, "86ce9cd8d0f5231742d51d7254aa4d9b4e33b5374fca2b02d4c52cdf23d00c84"),
            ("decoder_model_merged_quantized.onnx", 756_054, "94c77d1c3bca56389ce1fa54ae6fc0e794cd18029f1f3e6fdcda6c5e68745bec"),
            ("decoder_model_merged_quantized.onnx.data", 218_206_208, "ec729deef273e55bc3d3876f3c8cafd2c2d56859a2860450f43655a32f434095"),
            ("tokenizer.json", 1_816_684, "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
        ],
    },
    Model {
        name: "cohere-nano-int8",
        folder: "cohere-transcribe-2.0-nano",
        files: [
            ("encoder_model_quantized.onnx", 3_800_514, "818eae6e5d52019a98c537c68150d796d3b5a725307c52e7a9f2e988a317b654"),
            ("encoder_model_quantized.onnx.data", 527_570_944, "b2e99e5d39c41d1d6868a8d7cab7f7533538eb72f05e5fd7fe86d12ec02a6272"),
            ("decoder_model_merged_quantized.onnx", 391_513, "6dc858824f42bb568564b9f235d0bdcccd6eb1ba86de68be03847599a7e26737"),
            ("decoder_model_merged_quantized.onnx.data", 142_659_584, "41ef98c07d8549598ab5c7cf16699a4673d45f1f0071f8ad0a59cbbb9d1fdab8"),
            ("tokenizer.json", 1_816_684, "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
        ],
    },
];

impl Model {
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.1).sum()
    }
}

fn size(file: &Path) -> Option<u64> {
    file.metadata().ok().filter(|m| m.is_file()).map(|m| m.len())
}

/// Whether the engine can open this model: one of these with every file, by the size, or the folder of another.
pub fn installed(home: &Path, name: &str) -> bool {
    let folder = home.join("models").join(name); // a full path stays as it is
    match MODELS.iter().find(|m| m.name == name) {
        Some(m) => m.files.iter().all(|f| size(&folder.join(f.0)) == Some(f.1)),
        None => folder.is_dir(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    Canceled,
    /// The bytes that are missing.
    NoSpace(u64),
    Other(String),
}

/// A download going on, of one model after the other, in a thread of its own.
pub struct Download {
    pub models: Vec<&'static Model>,
    /// What is already here, of `size()`.
    bytes: Arc<AtomicU64>,
    checking: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    end: Receiver<Result<(), Failure>>,
}

impl Download {
    pub fn start(home: &Path, models: Vec<&'static Model>, repaint: impl Fn() + Send + 'static) -> Download {
        Self::from(SOURCE.into(), home, models, repaint)
    }

    pub fn size(&self) -> u64 {
        self.models.iter().map(|m| m.size()).sum()
    }

    fn from(source: String, home: &Path, models: Vec<&'static Model>, repaint: impl Fn() + Send + 'static) -> Download {
        let (send, end) = channel();
        let d = Download { models: models.clone(), bytes: Default::default(), checking: Default::default(), cancel: Default::default(), end };
        let work = Work {
            source,
            to: home.join("models"),
            bytes: d.bytes.clone(),
            checking: d.checking.clone(),
            cancel: d.cancel.clone(),
            repaint: Box::new(repaint),
        };
        std::thread::spawn(move || {
            let _ = send.send(work.all(&models));
            (work.repaint)();
        });
        d
    }

    /// How much is here, from 0 to 1, and whether it is being checked and not downloaded.
    pub fn progress(&self) -> (f32, bool) {
        ((self.bytes.load(Relaxed) as f64 / self.size() as f64) as f32, self.checking.load(Relaxed))
    }

    /// What was downloaded stays, and the next time goes on from there.
    pub fn cancel(&self) {
        self.cancel.store(true, Relaxed);
    }

    pub fn ended(&self) -> Option<Result<(), Failure>> {
        self.end.try_recv().ok()
    }
}

struct Work {
    source: String,
    to: PathBuf,
    bytes: Arc<AtomicU64>,
    checking: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    repaint: Box<dyn Fn() + Send>,
}

fn other(what: &str, file: &Path) -> impl FnOnce(std::io::Error) -> Failure {
    let what = format!("{what} {}", file.display());
    move |e| Failure::Other(format!("{what}: {e}"))
}

impl Work {
    fn all(&self, models: &[&Model]) -> Result<(), Failure> {
        std::fs::create_dir_all(&self.to).map_err(other("create", &self.to))?;
        let missing: u64 = models.iter().map(|m| self.missing(m)).sum();
        // and some room for Windows to go on working
        let needed = missing + 200_000_000;
        if let Some(free) = win::free_space(&self.to).filter(|&free| missing > 0 && free < needed) {
            return Err(Failure::NoSpace(needed - free));
        }
        let mut before = 0;
        for model in models {
            self.model(model, before)?;
            before += model.size();
        }
        Ok(())
    }

    fn missing(&self, model: &Model) -> u64 {
        let folder = self.to.join(model.name);
        let here = |f: &(&str, u64, &str)| {
            let there = size(&folder.join(f.0)) == Some(f.1);
            if there { f.1 } else { size(&folder.join(format!("{}.part", f.0))).unwrap_or(0).min(f.1) }
        };
        model.size() - model.files.iter().map(here).sum::<u64>()
    }

    /// The files take their names only when all of them are here and right.
    fn model(&self, model: &Model, mut before: u64) -> Result<(), Failure> {
        let folder = self.to.join(model.name);
        std::fs::create_dir_all(&folder).map_err(other("create", &folder))?;
        let part = |name: &str| folder.join(format!("{name}.part"));
        let mut new = Vec::new();
        for (name, size_of, hash) in &model.files {
            let file = folder.join(name);
            // one with the right name was checked before it got it
            if size(&file) != Some(*size_of) {
                self.file(&part(name), &format!("{}/{}/{name}", self.source, model.folder), *size_of, hash, before)?;
                new.push((part(name), file));
            }
            before += size_of;
            self.tell(before);
        }
        for (part, file) in new {
            std::fs::rename(&part, &file).map_err(other("replace", &file))?;
        }
        Ok(())
    }

    fn tell(&self, bytes: u64) {
        self.bytes.store(bytes, Relaxed);
        (self.repaint)();
    }

    fn file(&self, part: &Path, url: &str, size_of: u64, hash: &str, before: u64) -> Result<(), Failure> {
        let mut old = size(part).is_some_and(|s| s > 0);
        loop {
            if size(part).unwrap_or(0) < size_of {
                self.curl(part, url, before)?;
            }
            if size(part) == Some(size_of) && self.right(part, hash, before)? {
                return Ok(());
            }
            std::fs::remove_file(part).map_err(other("delete", part))?;
            // the piece that an old download left may be of another version: once more, from the start
            if !std::mem::take(&mut old) {
                return Err(Failure::Other(format!("wrong SHA-256, file discarded: {url}")));
            }
        }
    }

    fn right(&self, part: &Path, hash: &str, before: u64) -> Result<bool, Failure> {
        self.checking.store(true, Relaxed);
        let found = win::sha256(part, |_| !self.cancel.load(Relaxed));
        self.checking.store(false, Relaxed);
        self.tell(before + size(part).unwrap_or(0));
        if self.cancel.load(Relaxed) {
            return Err(Failure::Canceled);
        }
        Ok(found.map_err(other("read", part))? == hash)
    }

    /// The curl that comes with Windows, from where the file is.
    fn curl(&self, part: &Path, url: &str, before: u64) -> Result<(), Failure> {
        let program = win::system32("curl.exe");
        let mut command = Command::new(&program);
        command.args(["--location", "--fail", "--silent", "--show-error", "--retry", "3", "--connect-timeout", "30"]);
        // with no data for a minute the connection is dead
        command.args(["--speed-limit", "1", "--speed-time", "60", "--continue-at", "-", "--output"]).arg(part).arg(url);
        let mut child = win::spawn(command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()))
            .map_err(other("open", &program))?;
        loop {
            self.tell(before + size(part).unwrap_or(0));
            if self.cancel.load(Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Failure::Canceled);
            }
            match child.try_wait().map_err(other("wait for", &program))? {
                None => std::thread::sleep(Duration::from_millis(200)),
                Some(status) if status.success() => return Ok(()),
                Some(status) => {
                    let mut said = String::new();
                    if let Some(mut e) = child.stderr.take() {
                        let _ = std::io::Read::read_to_string(&mut e, &mut said);
                    }
                    let last = said.lines().last().map_or_else(|| status.to_string(), String::from);
                    return Err(Failure::Other(last));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_files_are_those_of_the_installer() {
        let script = include_str!("../../install.ps1");
        assert!(script.contains(SOURCE));
        for m in &MODELS {
            let from = script.find(&format!("\"{}\" = @(\"{}\"", m.name, m.folder)).unwrap();
            let list = &script[from..from + script[from..].find("})").unwrap()];
            assert_eq!(list.matches("\" = \"").count(), m.files.len());
            for (name, _, hash) in m.files {
                assert!(list.contains(&format!("\"{name}\" = \"{hash}\"")), "{} {name}", m.name);
            }
        }
    }

    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    static SMALL: Model =
        Model { name: "small", folder: "from", files: [("a", 3, ABC), ("b", 3, ABC), ("c", 3, ABC), ("d", 3, ABC), ("e", 3, ABC)] };

    static OTHER: Model =
        Model { name: "other", folder: "from", files: [("a", 3, ABC), ("b", 3, ABC), ("c", 3, ABC), ("d", 3, ABC), ("e", 3, ABC)] };

    fn get(home: &Path) -> Result<(), Failure> {
        let source = format!("file:///{}", home.display().to_string().replace('\\', "/"));
        let d = Download::from(source, home, vec![&SMALL, &OTHER], || {});
        d.end.recv().unwrap()
    }

    #[test]
    fn downloads_goes_on_and_checks() {
        let home = std::env::temp_dir().join(format!("luna_models_{}", std::process::id()));
        let (from, to) = (home.join("from"), home.join("models/small"));
        std::fs::create_dir_all(&from).unwrap();
        std::fs::create_dir_all(&to).unwrap();
        for f in ["a", "b", "c", "d"] {
            std::fs::write(from.join(f), "abc").unwrap();
        }
        std::fs::write(to.join("a.part"), "a").unwrap(); // goes on
        std::fs::write(to.join("b.part"), "x").unwrap(); // of another version: from the start
        std::fs::write(to.join("c.part"), "abc").unwrap(); // only to be checked
        // "e" is not there: what came before it waits, with no name yet
        assert!(matches!(get(&home), Err(Failure::Other(e)) if e.contains("curl")));
        assert!(!to.join("a").exists() && size(&to.join("d.part")) == Some(3));
        std::fs::write(from.join("e"), "abd").unwrap();
        assert!(matches!(get(&home), Err(Failure::Other(e)) if e.contains("wrong SHA-256")));
        std::fs::write(from.join("e"), "abc").unwrap();
        assert_eq!(get(&home), Ok(()));
        assert_eq!(std::fs::read(home.join("models/other/d")).unwrap(), b"abc");
        for f in SMALL.files {
            assert_eq!(std::fs::read(to.join(f.0)).unwrap(), b"abc");
            assert!(!to.join(format!("{}.part", f.0)).exists());
        }
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_model_with_a_file_missing_is_not_installed() {
        let home = std::env::temp_dir().join(format!("luna_installed_{}", std::process::id()));
        std::fs::create_dir_all(home.join("models/cohere-nano-int8")).unwrap();
        std::fs::create_dir_all(home.join("models/mine")).unwrap();
        assert!(!installed(&home, "cohere-nano-int8") && installed(&home, "mine") && !installed(&home, "other"));
        assert!(installed(Path::new("nowhere"), &home.display().to_string()));
        std::fs::remove_dir_all(home).unwrap();
    }
}
