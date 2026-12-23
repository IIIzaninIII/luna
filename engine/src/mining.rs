//! Trigger mining (phase C): saves the audio and score of every "near trigger".
//!
//! Whenever the score goes above `collect` (default 0.3, below the trigger threshold), it writes 3 s
//! before and 1 s after to `<dir>\<date_time>_<n>.wav` and appends a line to `<dir>\events.jsonl`:
//!   {"file": ..., "time": ..., "session": ..., "audio_s": ..., "max_score": ..., "fired": true|false}
//! `fired` = the event's max score went above the engine's threshold. After an event the next one waits 2 s, but
//! an event that did not fire never hides a trigger. Every 5 min a line
//! {"status": true, "time": ..., "session": ..., "audio_s": ...} is added with the total audio heard, so
//! false alarms per hour can be computed even if the process is closed without warning. The audio stays on
//! the local disk only.
//!
//! Several runs may mine into the same folder, even started in the same second: a clip takes the next free
//! number, and `session` is different in each run (label.py adds up the audio of each one).
//!
//! After an error only what could not be written is lost. If the folder is deleted, it is created again, with a
//! session that starts there: the audio heard before that had its false alarms in the deleted log.

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};

use luna_common::json::text as json_text;
use luna_common::note;
use luna_vad::wav;

use crate::detector::RATE;
use crate::process;

const BEFORE: usize = 3 * RATE;
const AFTER: usize = RATE;
const INTERVAL: u64 = 2 * RATE as u64;
const STATUS: u64 = 300 * RATE as u64;

struct Event {
    audio: Vec<i16>,
    missing: usize,
    max_score: f32,
    time: String,
    start: u64,
}

pub struct Miner {
    dir: PathBuf,
    /// As JSON.
    model: String,
    collect: f32,
    threshold: f32,
    ring: VecDeque<i16>,
    event: Option<Event>,
    /// Where the last event began, and whether it fired.
    last: Option<(u64, bool)>,
    total: u64,
    /// `total` when the session began.
    begin: u64,
    next_status: u64,
    n: u64,
    /// The run, `YYYYMMDD_HHMMSS_mmm-pid`. The clips' names have only its date and time.
    session: String,
}

fn line(dir: &Path, text: &str) -> Result<(), String> {
    let path = dir.join("events.jsonl");
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    // in a single write, or the lines of two runs could get mixed
    f.write_all(format!("{text}\n").as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
}

impl Miner {
    pub fn new(dir: &Path, collect: f32, threshold: f32, model: &Path) -> Result<Self, String> {
        let mut m = Miner {
            dir: dir.to_path_buf(),
            model: json_text(&model.to_string_lossy()),
            collect,
            threshold,
            ring: VecDeque::with_capacity(BEFORE + 4096),
            event: None,
            last: None,
            total: 0,
            begin: 0,
            next_status: STATUS,
            n: 0,
            session: String::new(),
        };
        m.start()?;
        Ok(m)
    }

    /// Starts a session: the folder and the first line of the log.
    fn start(&mut self) -> Result<(), String> {
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        line(
            &self.dir,
            &format!(
                "{{\"start\": true, \"time\": \"{}\", \"model\": {}, \"threshold\": {:?}, \"collect\": {:?}}}",
                process::now(),
                self.model,
                self.threshold,
                self.collect
            ),
        )?;
        self.session = format!("{}-{}", process::stamp(), std::process::id());
        self.begin = self.total;
        Ok(())
    }

    /// Someone may have deleted the folder, or the log, since the last line.
    fn check(&mut self) -> Result<(), String> {
        match self.dir.join("events.jsonl").try_exists() {
            Ok(false) => self.start(),
            _ => Ok(()),
        }
    }

    /// Receives every 16 kHz block and the score the detector gave it.
    pub fn feed(&mut self, block: &[i16], score: f32) -> Result<(), String> {
        self.total += block.len() as u64;
        let mut saved = Ok(());
        let (free, fired) = self.last.map_or((true, false), |(u, fired)| (self.total - u >= INTERVAL, fired));
        if let Some(ev) = self.event.as_mut() {
            let k = block.len().min(ev.missing);
            ev.audio.extend_from_slice(&block[..k]);
            ev.missing -= k;
            ev.max_score = ev.max_score.max(score);
            self.last = Some((ev.start, ev.max_score >= self.threshold));
            if ev.missing == 0 {
                let ev = self.event.take().unwrap();
                saved = self.save(ev);
            }
        } else if score >= self.collect && (free || score >= self.threshold && !fired) {
            let mut audio: Vec<i16> = self.ring.iter().copied().collect();
            audio.extend_from_slice(block);
            self.event = Some(Event { audio, missing: AFTER, max_score: score, time: process::now(), start: self.total });
            self.last = Some((self.total, score >= self.threshold));
        }
        self.ring.extend(block.iter().copied());
        while self.ring.len() > BEFORE {
            self.ring.pop_front();
        }
        if self.total >= self.next_status {
            self.next_status += STATUS;
            saved = saved.and(self.status());
        }
        saved
    }

    /// The end of the audio: saves the clip still open, with less than 1 s after the trigger, and the status.
    pub fn finish(&mut self) -> Result<(), String> {
        let saved = self.event.take().map_or(Ok(()), |ev| self.save(ev));
        saved.and(self.status())
    }

    /// Status line, with the audio heard so far.
    fn status(&mut self) -> Result<(), String> {
        self.check()?;
        line(
            &self.dir,
            &format!(
                "{{\"status\": true, \"time\": \"{}\", \"session\": \"{}\", \"audio_s\": {:.1}}}",
                process::now(),
                self.session,
                (self.total - self.begin) as f64 / RATE as f64
            ),
        )
    }

    fn save(&mut self, ev: Event) -> Result<(), String> {
        self.check()?;
        let name = loop {
            self.n += 1;
            let name = format!("{}_{:04}.wav", &self.session[..15], self.n);
            if wav::write_new(&self.dir.join(&name), &ev.audio)? {
                break name;
            }
        };
        let fired = ev.max_score >= self.threshold;
        line(
            &self.dir,
            &format!(
                "{{\"file\": \"{name}\", \"time\": \"{}\", \"session\": \"{}\", \"audio_s\": {:.2}, \"max_score\": {:.4}, \"fired\": {fired}}}",
                ev.time,
                self.session,
                ev.start.saturating_sub(self.begin) as f64 / RATE as f64,
                ev.max_score
            ),
        )?;
        note!(
            "{} mining: {name} score {:.2}{}",
            process::now(),
            ev.max_score,
            if fired { " (fired)" } else { "" }
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own for each test, which does not exist yet.
    fn folder(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("luna_mining_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn miner(dir: &Path) -> Miner {
        Miner::new(dir, 0.3, 0.45, Path::new("m.onnx")).unwrap()
    }

    /// A trigger with `value` in all the audio, up to the end of its clip and of the interval after it.
    fn trigger(m: &mut Miner, value: i16) -> Result<(), String> {
        m.feed(&[value; RATE], 0.9)?;
        let saved = m.feed(&[value; RATE], 0.0);
        m.feed(&[value; RATE], 0.0)?;
        saved
    }

    /// The value of a string key in each line that has it.
    fn values(dir: &Path, key: &str) -> Vec<String> {
        let log = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let after = |l: &str| Some(l.split_once(&format!("\"{key}\": \""))?.1.split_once('"')?.0.to_string());
        log.lines().filter_map(after).collect()
    }

    #[test]
    fn runs_of_the_same_second_keep_their_clips() {
        let dir = folder("same_second");
        let mut a = miner(&dir);
        std::thread::sleep(std::time::Duration::from_millis(40)); // more than a step of the clock
        let mut b = miner(&dir);
        assert_ne!(a.session, b.session);
        b.session.replace_range(..15, &a.session[..15]);
        trigger(&mut a, 1).unwrap();
        trigger(&mut b, 2).unwrap();
        trigger(&mut b, 3).unwrap();
        trigger(&mut a, 4).unwrap();
        let files = values(&dir, "file");
        let expected: Vec<String> = (1..=4).map(|n| format!("{}_{n:04}.wav", &a.session[..15])).collect();
        assert_eq!(files, expected);
        for (file, value) in files.iter().zip(1i16..) {
            assert_eq!(wav::read(&dir.join(file)).unwrap().0.last(), Some(&value), "{file}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_deleted_folder_comes_back_and_a_failure_loses_one_clip() {
        let dir = folder("gone");
        let mut m = miner(&dir);
        trigger(&mut m, 1).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::write(&dir, b"").unwrap(); // a file where the folder should be
        assert!(trigger(&mut m, 2).is_err());
        std::fs::remove_file(&dir).unwrap();
        trigger(&mut m, 3).unwrap();
        m.status().unwrap();
        let files = values(&dir, "file");
        assert_eq!(files.len(), 1);
        // nothing was skipped in the 3 s before the trigger
        assert!(wav::read(&dir.join(&files[0])).unwrap().0 == [vec![2; BEFORE], vec![3; RATE + AFTER]].concat());
        let log = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        assert!(log.starts_with("{\"start\": true"));
        assert!(log.ends_with("\"audio_s\": 1.0}\n"), "only what was heard since the folder came back: {log}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_end_of_the_audio_keeps_the_open_clip() {
        let dir = folder("end");
        let mut m = miner(&dir);
        m.feed(&[1; RATE], 0.0).unwrap();
        m.feed(&[2; RATE / 2], 0.9).unwrap();
        m.finish().unwrap();
        let files = values(&dir, "file");
        assert_eq!(files.len(), 1);
        assert_eq!(wav::read(&dir.join(&files[0])).unwrap().0, [vec![1; RATE], vec![2; RATE / 2]].concat());
        let log = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        assert!(log.ends_with("\"audio_s\": 1.5}\n"), "{log}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_weak_event_does_not_hide_the_trigger_after_it() {
        let dir = folder("weak");
        let mut m = miner(&dir);
        // in half seconds: a weak event, its trigger 1.5 s later, and a score that the engine does not fire on so soon
        for score in [0.35, 0.0, 0.0, 0.9, 0.0, 0.0, 0.9, 0.0, 0.0] {
            m.feed(&[1; RATE / 2], score).unwrap();
        }
        let log = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let fired = |l: &str| l.split_once("\"fired\": ").map(|(_, f)| f == "true}");
        assert_eq!(log.lines().filter_map(fired).collect::<Vec<_>>(), [false, true], "{log}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lines_of_several_runs_do_not_mix() {
        let dir = folder("lines");
        std::fs::create_dir_all(&dir).unwrap();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| (0..100).for_each(|_| line(&dir, "{\"file\": \"a.wav\"}").unwrap()));
            }
        });
        let log = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        assert_eq!(log, "{\"file\": \"a.wav\"}\n".repeat(800));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
