//! Trigger mining (phase C): saves the audio and score of every "near trigger".
//!
//! Whenever the score goes above `collect` (default 0.3, below the trigger threshold), it writes 3 s
//! before and 1 s after to `<dir>\<date_time>_<n>.wav` and appends a line to `<dir>\events.jsonl`:
//!   {"file": ..., "time": ..., "session": ..., "audio_s": ..., "max_score": ..., "fired": true|false}
//! `fired` = the event's max score went above the engine's threshold. Every 5 min a line
//! {"status": true, "time": ..., "session": ..., "audio_s": ...} is added with the total audio heard, so
//! false alarms per hour can be computed even if the process is closed without warning. The audio stays on
//! the local disk only.
//!
//! Several runs may mine into the same folder, even started in the same second: a clip takes the next free
//! number, and `session` is different in each run (label.py adds up the audio of each one).

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::detector::RATE;
use crate::process;
use crate::wav;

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
    collect: f32,
    threshold: f32,
    ring: VecDeque<i16>,
    event: Option<Event>,
    last: Option<u64>,
    total: u64,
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
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let time = process::now();
        line(
            dir,
            &format!(
                "{{\"start\": true, \"time\": \"{time}\", \"model\": {}, \"threshold\": {threshold:?}, \"collect\": {collect:?}}}",
                crate::json_text(&model.to_string_lossy())
            ),
        )?;
        Ok(Miner {
            dir: dir.to_path_buf(),
            collect,
            threshold,
            ring: VecDeque::with_capacity(BEFORE + 4096),
            event: None,
            last: None,
            total: 0,
            next_status: STATUS,
            n: 0,
            session: format!("{}-{}", process::stamp(), std::process::id()),
        })
    }

    /// Receives every 16 kHz block and the score the detector gave it.
    pub fn feed(&mut self, block: &[i16], score: f32) -> Result<(), String> {
        self.total += block.len() as u64;
        if let Some(ev) = self.event.as_mut() {
            let k = block.len().min(ev.missing);
            ev.audio.extend_from_slice(&block[..k]);
            ev.missing -= k;
            ev.max_score = ev.max_score.max(score);
            if ev.missing == 0 {
                let ev = self.event.take().unwrap();
                self.save(ev)?;
            }
        } else if score >= self.collect && self.last.is_none_or(|u| self.total - u >= INTERVAL) {
            let mut audio: Vec<i16> = self.ring.iter().copied().collect();
            audio.extend_from_slice(block);
            self.event = Some(Event { audio, missing: AFTER, max_score: score, time: process::now(), start: self.total });
            self.last = Some(self.total);
        }
        self.ring.extend(block.iter().copied());
        while self.ring.len() > BEFORE {
            self.ring.pop_front();
        }
        if self.total >= self.next_status {
            self.next_status += STATUS;
            self.status()?;
        }
        Ok(())
    }

    /// Status line (also called on a normal exit).
    pub fn status(&self) -> Result<(), String> {
        line(
            &self.dir,
            &format!(
                "{{\"status\": true, \"time\": \"{}\", \"session\": \"{}\", \"audio_s\": {:.1}}}",
                process::now(),
                self.session,
                self.total as f64 / RATE as f64
            ),
        )
    }

    fn save(&mut self, ev: Event) -> Result<(), String> {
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
                ev.start as f64 / RATE as f64,
                ev.max_score
            ),
        )?;
        eprintln!(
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
