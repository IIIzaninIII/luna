//! Minimal reader and writer for mono int16 PCM WAV, and the folder of the command WAVs. The reader accepts other
//! sample rates too (the caller resamples them, through the same path as the microphone).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Returns (samples, rate).
pub fn read(path: &Path) -> Result<(Vec<i16>, u32), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |m: &str| format!("{}: {m}", path.display());
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("not a WAV (RIFF/WAVE)"));
    }
    let mut pos = 12;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        let end = (body + size).min(bytes.len());
        match id {
            b"fmt " if end - body >= 16 => {
                let c = &bytes[body..end];
                let u16_ = |i: usize| u16::from_le_bytes([c[i], c[i + 1]]);
                let u32_ = |i: usize| u32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
                format = Some((u16_(0), u16_(2), u32_(4), u16_(14)));
            }
            b"data" => {
                let (tag, channels, rate, bits) = format.ok_or_else(|| bad("data chunk before fmt"))?;
                // 1 = PCM; 0xFFFE = WAVE_FORMAT_EXTENSIBLE (accepted if the rest matches)
                if !(tag == 1 || tag == 0xFFFE) || channels != 1 || rate == 0 || bits != 16 {
                    return Err(bad(&format!(
                        "use mono int16 WAV, preferably 16 kHz (found format {tag}, {channels} channel(s), {rate} Hz, {bits} bits)"
                    )));
                }
                let samples = bytes[body..end]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]))
                    .collect();
                return Ok((samples, rate));
            }
            _ => {}
        }
        pos = body + size + (size & 1);
    }
    Err(bad("no data chunk"))
}

/// Writes a 16 kHz mono int16 WAV incrementally. The header is updated after every block, so the
/// file stays valid even if the process is interrupted with Ctrl+C. The sizes in it only go up to 4 GB (37 h): before
/// that, the recording goes on in `<name>_2.wav`, `<name>_3.wav`...
pub struct Recorder {
    file: std::fs::File,
    /// The file it started in, if it may go on in others.
    path: Option<PathBuf>,
    bytes: u32,
    most_bytes: u32,
}

/// The most audio in one file of a recording (about 35 h).
const MOST_RECORDED: u32 = 4_000_000_000;

impl Recorder {
    /// Never over another recording: a file with this name is an error.
    pub fn create(path: &Path) -> Result<Self, String> {
        let recorder = std::fs::File::create_new(path).and_then(Self::on).map_err(|e| match e.kind() {
            std::io::ErrorKind::AlreadyExists => format!("{} is already there, and would be lost", path.display()),
            _ => format!("{}: {e}", path.display()),
        })?;
        Ok(Recorder { path: Some(path.to_path_buf()), ..recorder })
    }

    /// In a file that was just created.
    fn on(file: std::fs::File) -> std::io::Result<Self> {
        let mut g = Recorder { file, path: None, bytes: 0, most_bytes: MOST_RECORDED };
        g.header()?;
        Ok(g)
    }

    /// Goes on in the next file, with the first number that no other recording has.
    fn next_file(&mut self) -> Result<(), String> {
        let Some(path) = &self.path else { return Err("too long for a WAV".into()) };
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        for n in 2.. {
            let next = path.with_file_name(format!("{stem}_{n}.wav"));
            match std::fs::File::create_new(&next) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                file => {
                    (self.file, self.bytes) = (file.map_err(|e| format!("{}: {e}", next.display()))?, 0);
                    break;
                }
            }
        }
        Ok(())
    }

    fn header(&mut self) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let rate = crate::RATE as u32;
        let mut h = Vec::with_capacity(44);
        h.extend_from_slice(b"RIFF");
        h.extend_from_slice(&(36 + self.bytes).to_le_bytes());
        h.extend_from_slice(b"WAVEfmt ");
        h.extend_from_slice(&16u32.to_le_bytes());
        h.extend_from_slice(&1u16.to_le_bytes()); // PCM
        h.extend_from_slice(&1u16.to_le_bytes()); // mono
        h.extend_from_slice(&rate.to_le_bytes());
        h.extend_from_slice(&(rate * 2).to_le_bytes());
        h.extend_from_slice(&2u16.to_le_bytes());
        h.extend_from_slice(&16u16.to_le_bytes());
        h.extend_from_slice(b"data");
        h.extend_from_slice(&self.bytes.to_le_bytes());
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&h)?;
        self.file.seek(SeekFrom::End(0))?;
        Ok(())
    }

    pub fn write(&mut self, samples: &[i16]) -> Result<(), String> {
        use std::io::Write;
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        if self.bytes as usize + data.len() > self.most_bytes as usize {
            self.next_file()?;
            self.header().map_err(|e| format!("write wav: {e}"))?;
        }
        self.file.write_all(&data).map_err(|e| format!("write wav: {e}"))?;
        self.bytes += data.len() as u32;
        self.header().map_err(|e| format!("write wav: {e}"))
    }
}

/// All the command WAVs together stay below this (about 4 h of speech): one command may go on for hours.
const MOST_BYTES: u64 = 500_000_000;

/// The folder of the command WAVs, where only the newest commands stay. It only ever deletes files with a name the
/// programs give (see [`command_of`]): the folder may have other recordings.
pub struct Folder {
    dir: PathBuf,
    keep: usize,
    most_bytes: u64,
    /// The name of the command being written.
    last: String,
    /// The commands in the folder and their last change, oldest first, in the order this run found them. Dates are not
    /// enough to tell the newest: the clock may go back.
    order: Vec<(String, SystemTime)>,
}

impl Folder {
    /// Creates the folder if it is not there. `keep`: how many commands stay in it.
    pub fn open(dir: &Path, keep: usize) -> Result<Self, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let (dir, keep) = (dir.to_path_buf(), keep.max(1));
        Ok(Folder { dir, keep, most_bytes: MOST_BYTES, last: String::new(), order: Vec::new() })
    }

    /// Writes a piece of a command and returns its path. `name` is for the first piece; the others get that same
    /// name and their number, because a command is kept or deleted whole. The name changes if another recording has it.
    pub fn save(&mut self, name: &str, part: u32, audio: &[i16]) -> Result<PathBuf, String> {
        let file = if part > 1 && !self.last.is_empty() {
            format!("{}_{part}.wav", self.last)
        } else {
            self.last = self.free(name, audio);
            format!("{}.wav", self.last)
        };
        let path = self.dir.join(file);
        if write(&path, audio).is_err() {
            // someone may have deleted or renamed the folder since the last command
            let _ = std::fs::create_dir_all(&self.dir);
            write(&path, audio)?;
        }
        if part <= 1 {
            // a file heard again gives the same names: the other pieces of the last time are not of this command
            let _ = (2..).try_for_each(|n| std::fs::remove_file(self.dir.join(format!("{}_{n}.wav", self.last))));
        }
        self.prune();
        Ok(path)
    }

    /// `<file>_0000724ms` or, if a command of another file with the same name has it, `<file>-2_0000724ms`, `-3`... The
    /// same file heard again takes the place of its commands: one has the audio of the other, up to where the shorter one
    /// ends. If a lower number is free by then, it takes that one.
    fn free(&self, name: &str, audio: &[i16]) -> String {
        let Some((file, at)) = name.rsplit_once('_').filter(|(_, at)| at.ends_with("ms")) else { return name.into() };
        let ours = |name: &String| {
            let path = self.dir.join(format!("{name}.wav"));
            !path.exists() || read(&path).is_ok_and(|(other, _)| other.iter().zip(audio).all(|(a, b)| a == b))
        };
        let mut names = std::iter::once(name.to_string()).chain((2..).map(|n| format!("{file}-{n}_{at}")));
        names.find(ours).unwrap()
    }

    /// Deletes the oldest commands beyond `keep` and [`MOST_BYTES`], never the last one.
    fn prune(&mut self) {
        let Ok(files) = std::fs::read_dir(&self.dir) else { return };
        // of each command: last change, bytes and files
        let mut commands: BTreeMap<String, (SystemTime, u64, Vec<PathBuf>)> = BTreeMap::new();
        for file in files.flatten() {
            let (Some(name), Ok(data)) = (command_of(&file.file_name().to_string_lossy()), file.metadata()) else { continue };
            let c = commands.entry(name).or_insert((SystemTime::UNIX_EPOCH, 0, Vec::new()));
            c.0 = c.0.max(data.modified().unwrap_or(SystemTime::UNIX_EPOCH));
            c.1 += data.len();
            c.2.push(file.path());
        }
        // what is new here, or changed, is from another run: older than the last command, and only than that one
        let last = self.last.to_lowercase();
        self.order.retain(|(name, date)| *name != last && commands.get(name).is_some_and(|c| c.0 == *date));
        let known: HashSet<&String> = self.order.iter().map(|(name, _)| name).collect();
        let mut new: Vec<_> = commands.iter().map(|(name, c)| (name.clone(), c.0)).collect();
        new.retain(|(name, _)| !known.contains(name));
        new.sort_by_key(|(name, date)| (*name == last, *date));
        self.order.extend(new);
        let mut total = 0;
        for (i, (name, _)) in self.order.iter().rev().enumerate() {
            let Some((_, bytes, files)) = commands.get(name) else { continue };
            total += bytes;
            if i >= self.keep || (i > 0 && total > self.most_bytes) {
                for file in files {
                    let _ = std::fs::remove_file(file);
                }
            }
        }
    }
}

/// A whole 16 kHz WAV, or none: what is left of one that failed is deleted.
fn write(path: &Path, audio: &[i16]) -> Result<(), String> {
    fill(std::fs::File::create(path), path, audio)
}

/// The same, but never over another file: false if there is one with this name.
pub fn write_new(path: &Path, audio: &[i16]) -> Result<bool, String> {
    match std::fs::File::create_new(path) {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        file => fill(file, path, audio).map(|()| true),
    }
}

fn fill(file: std::io::Result<std::fs::File>, path: &Path, audio: &[i16]) -> Result<(), String> {
    let error = |e| format!("{}: {e}", path.display());
    let file = file.map_err(error)?; // a file that is there and cannot be replaced is left alone
    let done = Recorder::on(file).map_err(error).and_then(|mut wav| wav.write(audio));
    if done.is_err() {
        let _ = std::fs::remove_file(path);
    }
    done
}

/// The command a WAV belongs to, if the programs wrote it: `20261222_101530_123.wav` (live; the clips of --mine have
/// four digits in the end) or `<file>_0000724ms.wav` (--wav, --stdin), with `_2`, `_3`... in the pieces after the first.
fn command_of(file: &str) -> Option<String> {
    let file = file.to_lowercase();
    let name = file.strip_suffix(".wav")?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let first = |name: &str| {
        let parts: Vec<&str> = name.split('_').collect();
        let live = parts.iter().map(|s| s.len()).eq([8, 6, 3]) && parts.iter().all(|s| digits(s));
        let position = name.strip_suffix("ms").and_then(|n| n.rsplit_once('_'));
        live || position.is_some_and(|(_, at)| at.len() >= 7 && digits(at))
    };
    match name.rsplit_once('_') {
        Some((command, part)) if digits(part) && first(command) => Some(command.into()),
        _ => first(name).then(|| name.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty folder of its own for each test.
    fn empty(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("luna_vad_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    #[test]
    fn a_file_cut_anywhere_is_an_error_or_shorter() {
        let path = std::env::temp_dir().join(format!("luna_vad_cut_{}.wav", std::process::id()));
        write(&path, &[7; 4]).unwrap();
        let whole = std::fs::read(&path).unwrap();
        for n in 0..whole.len() {
            std::fs::write(&path, &whole[..n]).unwrap();
            assert_eq!(read(&path).ok(), (n >= 44).then(|| (vec![7; (n - 44) / 2], 16_000)), "{n} bytes");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn only_the_names_the_programs_give_are_commands() {
        let of = |file: &str| command_of(file);
        assert_eq!(of("20261222_101530_123.wav").as_deref(), Some("20261222_101530_123"));
        assert_eq!(of("20261222_101530_123_2.wav").as_deref(), Some("20261222_101530_123"));
        assert_eq!(of("Minha fala_0000724ms.WAV").as_deref(), Some("minha fala_0000724ms"));
        assert_eq!(of("a_b_12345678ms_13.wav").as_deref(), Some("a_b_12345678ms"));
        for other in [
            "20261222_101530_0001.wav", // --mine
            "20261222_101530.wav",
            "20261222_101530_123_.wav",
            "20261222_101530_123.flac",
            "20261222_101530_abc.wav",
            "recording_724ms.wav",
            "ms.wav",
            "0000724ms.wav",
            "_2.wav",
            ".wav",
            "luna 1.wav",
        ] {
            assert_eq!(of(other), None, "{other}");
        }
    }

    #[test]
    fn old_commands_go_whole_and_nothing_else_goes() {
        let dir = empty("prune");
        for other in ["luna.wav", "zz.wav", "20261222_101530_0001.wav"] {
            std::fs::write(dir.join(other), b"mine").unwrap();
        }
        // from before this run, though their dates are still to come: these only tell which of the two is older
        for (name, s) in [("zz_0000000ms.wav", 1_000_000), ("yy_0000000ms.wav", 2_000_000)] {
            std::fs::write(dir.join(name), b"old").unwrap();
            let old = std::fs::File::options().write(true).open(dir.join(name)).unwrap();
            old.set_modified(SystemTime::now() + std::time::Duration::from_secs(s)).unwrap();
        }
        let ours = |dir: &Path| names(dir).into_iter().filter(|n| command_of(n).is_some()).collect::<Vec<_>>();
        let mut folder = Folder::open(&dir, 2).unwrap();
        folder.save("20261222_101530_100", 1, &[1; 160]).unwrap();
        assert_eq!(ours(&dir), ["20261222_101530_100.wav", "yy_0000000ms.wav"]);
        for (name, part) in [("", 2), ("", 3), ("20261222_101531_200", 1)] {
            let path = folder.save(name, part, &[1; 160]).unwrap();
            assert!(path.exists());
        }
        assert_eq!(
            ours(&dir),
            ["20261222_101530_100.wav", "20261222_101530_100_2.wav", "20261222_101530_100_3.wav", "20261222_101531_200.wav"]
        );
        // the clock went back: the newest is still the last one written
        assert!(folder.save("20250101_000000_000", 1, &[1; 160]).unwrap().exists());
        assert_eq!(ours(&dir), ["20250101_000000_000.wav", "20261222_101531_200.wav"]);
        // one deleted by hand does not take a place
        std::fs::remove_file(dir.join("20250101_000000_000.wav")).unwrap();
        folder.save("20261222_101532_300", 1, &[1; 160]).unwrap();
        assert_eq!(ours(&dir), ["20261222_101531_200.wav", "20261222_101532_300.wav"]);
        // the same one again, in fewer pieces: a file heard twice with other options
        for (name, part) in [("", 2), ("", 3), ("20261222_101532_300", 1)] {
            folder.save(name, part, &[1; 160]).unwrap();
        }
        assert_eq!(ours(&dir), ["20261222_101531_200.wav", "20261222_101532_300.wav"]);
        assert_eq!(names(&dir).len(), 5);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn another_file_with_the_same_name_does_not_replace_the_first() {
        let dir = empty("same_name");
        let mut folder = Folder::open(&dir, 50).unwrap();
        let mut save = |part, audio: &[i16]| {
            let path = folder.save("luna_0000724ms", part, audio).unwrap();
            assert_eq!(read(&path).unwrap().0, audio);
            names(&dir)
        };
        save(1, &[1; 160]);
        assert_eq!(save(2, &[1; 80]), ["luna_0000724ms.wav", "luna_0000724ms_2.wav"]);
        save(1, &[2; 160]);
        let both = ["luna-2_0000724ms.wav", "luna-2_0000724ms_2.wav", "luna_0000724ms.wav", "luna_0000724ms_2.wav"];
        assert_eq!(save(2, &[2; 80]), both);
        // each one heard again, now shorter or longer, takes its own place
        assert_eq!(save(1, &[2; 100]), [both[0], both[2], both[3]]);
        assert_eq!(save(1, &[1; 200]), [both[0], both[2]]);
        // what cannot be read is not ours to replace
        std::fs::write(dir.join(both[0]), b"mine").unwrap();
        assert_eq!(save(1, &[2; 160]), [both[0], "luna-3_0000724ms.wav", both[2]]);
        assert_eq!(command_of("luna-2_0000724ms_2.wav").as_deref(), Some("luna-2_0000724ms"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_long_recording_goes_on_in_other_files() {
        let dir = empty("long");
        std::fs::write(dir.join("a_3.wav"), b"mine").unwrap();
        let mut recorder = Recorder { most_bytes: 1000, ..Recorder::create(&dir.join("a.wav")).unwrap() };
        let heard: Vec<i16> = (0..1600).collect();
        for block in heard.chunks(160) {
            recorder.write(block).unwrap();
        }
        assert_eq!(names(&dir), ["a.wav", "a_2.wav", "a_3.wav", "a_4.wav", "a_5.wav"]);
        assert_eq!(std::fs::read(dir.join("a_3.wav")).unwrap(), b"mine");
        // blocks stay whole, and nothing is lost between two files
        let files = ["a.wav", "a_2.wav", "a_4.wav", "a_5.wav"].map(|name| read(&dir.join(name)).unwrap().0);
        assert_eq!(files.each_ref().map(Vec::len), [480, 480, 480, 160]);
        assert_eq!(files.concat(), heard);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_recording_is_never_replaced() {
        let dir = empty("recorder");
        let path = dir.join("a.wav");
        Recorder::create(&path).unwrap().write(&[7; 160]).unwrap();
        assert!(Recorder::create(&path).is_err_and(|e| e.contains("already there")));
        assert_eq!(read(&path).unwrap().0, [7; 160]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_the_last_command_may_be_larger_than_the_limit() {
        let dir = empty("bytes");
        let mut folder = Folder { most_bytes: 1000, ..Folder::open(&dir, 50).unwrap() };
        for name in ["20261222_101530_100", "20261222_101531_100", "20261222_101532_100"] {
            folder.save(name, 1, &[1; 160]).unwrap(); // 364 bytes
        }
        assert_eq!(names(&dir), ["20261222_101531_100.wav", "20261222_101532_100.wav"]);
        folder.save("", 2, &[1; 1600]).unwrap();
        assert_eq!(names(&dir), ["20261222_101532_100.wav", "20261222_101532_100_2.wav"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_commands_of_another_run_are_as_new_as_they_are() {
        let dir = empty("two_runs");
        let (mut live, mut file) = (Folder::open(&dir, 2).unwrap(), Folder::open(&dir, 2).unwrap());
        let save = |folder: &mut Folder, name, part| {
            folder.save(name, part, &[1; 160]).unwrap();
            names(&dir)
        };
        save(&mut live, "20261222_101530_100", 1);
        save(&mut live, "20261222_101531_100", 1);
        assert_eq!(save(&mut file, "Luna_0000724ms", 1), ["20261222_101531_100.wav", "Luna_0000724ms.wav"]);
        assert_eq!(save(&mut live, "20261222_101532_100", 1), ["20261222_101532_100.wav", "Luna_0000724ms.wav"]);
        assert_eq!(save(&mut file, "Luna_0009000ms", 1), ["20261222_101532_100.wav", "Luna_0009000ms.wav"]);
        // the command in progress is the newest one, whatever came from the other run since its first piece
        save(&mut live, "20261222_101532_100", 2);
        assert_eq!(
            save(&mut live, "20261222_101533_100", 1),
            ["20261222_101532_100.wav", "20261222_101532_100_2.wav", "20261222_101533_100.wav"]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_command_that_another_run_is_still_writing_is_new() {
        let dir = empty("still_writing");
        let (mut live, mut file) = (Folder::open(&dir, 2).unwrap(), Folder::open(&dir, 2).unwrap());
        live.save("20261222_101530_100", 1, &[1; 160]).unwrap();
        file.save("luna_0000724ms", 1, &[1; 160]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50)); // the dates of files change 64 times a second
        live.save("", 2, &[1; 160]).unwrap();
        file.save("luna_0009000ms", 1, &[1; 160]).unwrap();
        assert_eq!(names(&dir), ["20261222_101530_100.wav", "20261222_101530_100_2.wav", "luna_0009000ms.wav"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_deleted_folder_comes_back() {
        let dir = empty("gone");
        let mut folder = Folder::open(&dir, 50).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let path = folder.save("20261222_101530_123", 1, &[7; 160]).unwrap();
        assert_eq!(read(&path).unwrap(), (vec![7; 160], 16_000));
        std::fs::remove_dir_all(&dir).unwrap();
        // a file where the folder should be: an error, and nothing is left behind
        std::fs::write(&dir, b"").unwrap();
        assert!(folder.save("20261222_101531_123", 1, &[7; 160]).is_err());
        std::fs::remove_file(&dir).unwrap();
    }

    #[test]
    fn a_protected_file_with_the_name_of_a_command_stays_as_it_is() {
        let dir = empty("protected");
        let path = dir.join("20261222_101530_123.wav");
        std::fs::write(&path, b"mine").unwrap();
        let free = std::fs::metadata(&path).unwrap().permissions();
        let mut protected = free.clone();
        protected.set_readonly(true);
        std::fs::set_permissions(&path, protected).unwrap();
        let mut folder = Folder::open(&dir, 50).unwrap();
        assert!(folder.save("20261222_101530_123", 1, &[7; 160]).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"mine");
        assert!(folder.save("20261222_101531_123", 1, &[7; 160]).is_ok());
        std::fs::set_permissions(&path, free).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
}
