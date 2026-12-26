//! The models, and llama.cpp: which speech models there are, whether they are here, and downloading them all. Those of
//! speech are the ones of install.ps1, and those of language are in luna_common.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, channel};
use std::sync::Arc;
use std::time::{Duration, Instant};

use luna_common::llms::{BEST, File, LLAMA, LLAMA_FILES, LLAMA_OPEN, Llm, SMALL};

use crate::win::{self, Machine};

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

/// What a download is for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum What {
    Speech(&'static str),
    Llm,
    Llama,
}

/// Files that are only of use together, and where they go.
#[derive(Clone, Debug)]
pub struct Item {
    pub what: What,
    /// In the folder of Luna.
    folder: PathBuf,
    files: Vec<Part>,
}

#[derive(Clone, Debug)]
struct Part {
    name: &'static str,
    url: String,
    size: u64,
    sha256: &'static str,
}

/// Where llama.cpp is until it is whole.
const LLAMA_NEW: &str = "llama.new";

impl Item {
    pub fn speech(model: &Model) -> Item {
        Self::speech_from(SOURCE, model)
    }

    fn speech_from(source: &str, model: &Model) -> Item {
        let part = |f: &(&'static str, u64, &'static str)| {
            Part { name: f.0, url: format!("{source}/{}/{}", model.folder, f.0), size: f.1, sha256: f.2 }
        };
        let folder = Path::new("models").join(model.name);
        Item { what: What::Speech(model.name), folder, files: model.files.iter().map(part).collect() }
    }

    pub fn llm(model: &Llm) -> Item {
        let folder = Path::new("models/llm").join(model.name);
        Item { what: What::Llm, folder, files: Self::parts(&model.source(), model.files) }
    }

    pub fn llama() -> Item {
        Item { what: What::Llama, folder: LLAMA_NEW.into(), files: Self::parts(LLAMA, &LLAMA_FILES) }
    }

    fn parts(source: &str, files: &[File]) -> Vec<Part> {
        let part = |f: &File| Part { name: f.name(), url: format!("{source}/{}", f.path), size: f.size, sha256: f.sha256 };
        files.iter().map(part).collect()
    }

    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// A download going on, of one item after the other, in a thread of its own.
pub struct Download {
    pub items: Vec<Item>,
    /// What is already here, of `size()`.
    bytes: Arc<AtomicU64>,
    /// Bytes per second, lately.
    speed: Arc<AtomicU64>,
    checking: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    end: Receiver<Result<(), Failure>>,
}

impl Download {
    /// `mbps`: at most so many megabits per second, or 0 for no limit.
    pub fn start(home: &Path, items: Vec<Item>, mbps: f64, repaint: impl Fn() + Send + 'static) -> Download {
        let (send, end) = channel();
        let d = Download {
            items: items.clone(),
            bytes: Default::default(),
            speed: Default::default(),
            checking: Default::default(),
            cancel: Default::default(),
            end,
        };
        let work = Work {
            home: home.into(),
            limit: (mbps * 125_000.0) as u64,
            bytes: d.bytes.clone(),
            speed: d.speed.clone(),
            checking: d.checking.clone(),
            cancel: d.cancel.clone(),
            repaint: Box::new(repaint),
        };
        std::thread::spawn(move || {
            let _ = send.send(work.all(&items));
            (work.repaint)();
        });
        d
    }

    pub fn size(&self) -> u64 {
        self.items.iter().map(Item::size).sum()
    }

    /// How much is here, from 0 to 1, and whether it is being checked and not downloaded.
    pub fn progress(&self) -> (f32, bool) {
        ((self.bytes.load(Relaxed) as f64 / self.size() as f64) as f32, self.checking.load(Relaxed))
    }

    /// Bytes per second, and the seconds until the end if it goes on like this. None while nothing comes.
    pub fn pace(&self) -> Option<(u64, u64)> {
        let speed = self.speed.load(Relaxed);
        (speed > 0).then(|| (speed, self.size().saturating_sub(self.bytes.load(Relaxed)).div_ceil(speed)))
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
    home: PathBuf,
    /// Bytes per second, or 0.
    limit: u64,
    bytes: Arc<AtomicU64>,
    speed: Arc<AtomicU64>,
    checking: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    repaint: Box<dyn Fn() + Send>,
}

fn other(what: &str, file: &Path) -> impl FnOnce(std::io::Error) -> Failure {
    let what = format!("{what} {}", file.display());
    move |e| Failure::Other(format!("{what}: {e}"))
}

impl Work {
    fn all(&self, items: &[Item]) -> Result<(), Failure> {
        let missing: u64 = items.iter().map(|i| self.missing(i)).sum();
        let open = if items.iter().any(|i| i.what == What::Llama) { LLAMA_OPEN } else { 0 };
        // and some room for Windows to go on working
        let needed = missing + open + 200_000_000;
        if let Some(free) = win::free_space(&self.home).filter(|&free| missing > 0 && free < needed) {
            return Err(Failure::NoSpace(needed - free));
        }
        let mut before = 0;
        for item in items {
            self.item(item, before)?;
            before += item.size();
        }
        Ok(())
    }

    fn missing(&self, item: &Item) -> u64 {
        let folder = self.home.join(&item.folder);
        let here = |f: &Part| {
            let there = size(&folder.join(f.name)) == Some(f.size);
            if there { f.size } else { size(&folder.join(format!("{}.part", f.name))).unwrap_or(0).min(f.size) }
        };
        item.size() - item.files.iter().map(here).sum::<u64>()
    }

    /// The files take their names only when all of them are here and right.
    fn item(&self, item: &Item, mut before: u64) -> Result<(), Failure> {
        let folder = self.home.join(&item.folder);
        std::fs::create_dir_all(&folder).map_err(other("create", &folder))?;
        let part = |name: &str| folder.join(format!("{name}.part"));
        let mut new = Vec::new();
        for f in &item.files {
            let file = folder.join(f.name);
            // one with the right name was checked before it got it
            if size(&file) != Some(f.size) {
                self.file(&part(f.name), &f.url, f.size, f.sha256, before)?;
                new.push((part(f.name), file));
            }
            before += f.size;
            self.tell(before);
        }
        for (part, file) in new {
            std::fs::rename(&part, &file).map_err(other("replace", &file))?;
        }
        if item.what == What::Llama { self.unpack(&folder, item) } else { Ok(()) }
    }

    /// In a folder apart, which takes its name at the end: with llama-server there, it is all there.
    fn unpack(&self, folder: &Path, item: &Item) -> Result<(), Failure> {
        let (open, to) = (folder.join("open"), self.home.join("llama"));
        let clear = |d: &Path| if d.exists() { std::fs::remove_dir_all(d).map_err(other("delete", d)) } else { Ok(()) };
        clear(&open)?;
        std::fs::create_dir_all(&open).map_err(other("create", &open))?;
        self.checking.store(true, Relaxed);
        let done = item.files.iter().try_for_each(|f| {
            // the tar that comes with Windows opens zips too
            let mut tar = Command::new(win::system32("tar.exe"));
            self.run(tar.arg("-xf").arg(folder.join(f.name)).arg("-C").arg(&open), || {})
        });
        self.checking.store(false, Relaxed);
        done?;
        if !open.join("llama-server.exe").is_file() {
            return Err(Failure::Other(format!("no llama-server.exe in {}", item.files[0].name)));
        }
        clear(&to)?;
        std::fs::rename(&open, &to).map_err(other("replace", &to))?;
        clear(folder)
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
        let mut command = Command::new(win::system32("curl.exe"));
        command.args(["--location", "--fail", "--silent", "--show-error", "--retry", "3", "--connect-timeout", "30"]);
        if self.limit > 0 {
            command.args(["--limit-rate", &self.limit.to_string()]);
        }
        // with no data for a minute the connection is dead
        command.args(["--speed-limit", "1", "--speed-time", "60", "--continue-at", "-", "--output"]).arg(part).arg(url);
        // what was already here did not come now
        let mut pace = Pace::default();
        let done = self.run(&mut command, || {
            let here = size(part).unwrap_or(0);
            self.speed.store(pace.see(Instant::now(), here), Relaxed);
            self.tell(before + here);
        });
        self.speed.store(0, Relaxed);
        done
    }

    /// Until it ends, or until somebody stops the download.
    fn run(&self, command: &mut Command, mut look: impl FnMut()) -> Result<(), Failure> {
        let program = PathBuf::from(command.get_program());
        let mut child = win::spawn(command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()))
            .map_err(other("open", &program))?;
        loop {
            look();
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

/// How fast a file grows, by its last seconds: the connection goes up and down all the time.
#[derive(Default)]
struct Pace(VecDeque<(Instant, u64)>);

impl Pace {
    const LAST: Duration = Duration::from_secs(15);

    /// Bytes per second, or 0 while it is too soon to tell.
    fn see(&mut self, now: Instant, size: u64) -> u64 {
        self.0.push_back((now, size));
        while self.0.front().is_some_and(|(t, _)| now - *t > Self::LAST) {
            self.0.pop_front();
        }
        let (first, before) = self.0[0];
        let time = (now - first).as_secs_f64();
        if time < 2.0 { 0 } else { (size.saturating_sub(before) as f64 / time) as u64 }
    }
}

/// The one for this computer, or none if no model of these would open here. The best one was measured with 12 GB in the card
/// and 32 of memory, and needs 12 free.
pub fn suggested(m: &Machine) -> Option<&'static Llm> {
    match m.gpu {
        // a card of 12 GB says a little less
        11.9.. if m.memory >= 23.0 => Some(BEST),
        7.9.. => Some(SMALL),
        _ => None,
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
    static FIRST: Model =
        Model { name: "small", folder: "from", files: [("a", 3, ABC), ("b", 3, ABC), ("c", 3, ABC), ("d", 3, ABC), ("e", 3, ABC)] };

    static OTHER: Model =
        Model { name: "other", folder: "from", files: [("a", 3, ABC), ("b", 3, ABC), ("c", 3, ABC), ("d", 3, ABC), ("e", 3, ABC)] };

    fn get(home: &Path) -> Result<(), Failure> {
        let source = format!("file:///{}", home.display().to_string().replace('\\', "/"));
        let d = Download::start(home, [&FIRST, &OTHER].map(|m| Item::speech_from(&source, m)).into(), 0.0, || {});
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
        for f in FIRST.files {
            assert_eq!(std::fs::read(to.join(f.0)).unwrap(), b"abc");
            assert!(!to.join(format!("{}.part", f.0)).exists());
        }
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn how_fast() {
        let (start, mut pace) = (Instant::now(), Pace::default());
        let mut at = |s: u64, size| pace.see(start + Duration::from_secs(s), size);
        // 5000 were already here
        assert_eq!([at(0, 5000), at(1, 6000), at(2, 7000), at(10, 15_000)], [0, 0, 1000, 1000]);
        // then it slows down, and stops
        assert_eq!([at(25, 15_000), at(41, 15_000)], [0, 0]);
    }

    #[test]
    fn llama_is_opened_and_takes_its_place_whole() {
        let home = std::env::temp_dir().join(format!("luna_llama_{}", std::process::id()));
        let from = home.join("from");
        std::fs::create_dir_all(&from).unwrap();
        let zip = |name: &'static str, inside: &str| {
            std::fs::write(from.join(inside), "abc").unwrap();
            let mut tar = Command::new(win::system32("tar.exe"));
            assert!(tar.arg("-acf").arg(from.join(name)).arg("-C").arg(&from).arg(inside).status().unwrap().success());
            let sha256 = win::sha256(&from.join(name), |_| true).unwrap().leak();
            let url = format!("file:///{}/{name}", from.display().to_string().replace('\\', "/"));
            Part { name, url, size: size(&from.join(name)).unwrap(), sha256 }
        };
        let (dll, server) = (zip("a.zip", "cuda.dll"), zip("b.zip", "llama-server.exe"));
        let get = |files: &[&Part]| {
            let files = files.iter().map(|f| (*f).clone()).collect();
            let item = Item { what: What::Llama, folder: LLAMA_NEW.into(), files };
            // with a limit that these do not reach
            Download::start(&home, vec![item], 100.0, || {}).end.recv().unwrap()
        };
        assert!(matches!(get(&[&dll]), Err(Failure::Other(e)) if e.contains("no llama-server.exe")));
        assert!(luna_common::llms::llama(&home).is_none());
        assert_eq!(get(&[&server, &dll]), Ok(()));
        assert!(luna_common::llms::llama(&home).is_some() && home.join("llama/cuda.dll").is_file());
        assert!(!home.join(LLAMA_NEW).exists());
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn what_goes_where() {
        let all: Vec<Item> = luna_common::llms::LLMS.iter().map(Item::llm).chain([Item::llama()]).collect();
        for item in &all {
            assert!(item.files.iter().all(|f| f.url.starts_with("https://") && !f.name.contains('/')), "{item:?}");
        }
        let best = &all[0];
        assert_eq!(best.size(), BEST.size());
        assert_eq!(Path::new("x").join(&best.folder).join(best.files[0].name), BEST.path(Path::new("x")));
        let name = |gpu, memory| suggested(&Machine { gpu, driver: 600, memory }).map(|m| m.name);
        assert_eq!([name(11.99, 31.2), name(24.0, 63.0)], [Some(BEST.name); 2]);
        assert_eq!([name(11.99, 15.8), name(8.0, 31.2)], [Some(SMALL.name); 2]);
        assert_eq!([name(6.0, 63.0), name(0.0, 63.0)], [None; 2]);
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
