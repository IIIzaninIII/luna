//! Trigger mining (phase C): saves the audio and score of every "near trigger".
//!
//! Whenever the score goes above `collect` (default 0.3, below the trigger threshold), it writes 3 s
//! before and 1 s after to `<dir>\<date_time>_<n>.wav` and appends a line to `<dir>\events.jsonl`:
//!   {"file": ..., "time": ..., "audio_s": ..., "max_score": ..., "fired": true|false}
//! `fired` = the event's max score went above the engine's threshold. Every 5 min a line
//! {"status": true, "time": ..., "audio_s": ...} is added with the total audio heard, so false
//! alarms per hour can be computed even if the process is closed without warning. The audio stays on
//! the local disk only.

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
    session: String,
}

fn line(dir: &Path, text: &str) -> Result<(), String> {
    let path = dir.join("events.jsonl");
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    writeln!(f, "{text}").map_err(|e| format!("{}: {e}", path.display()))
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
            session: time.replace(['-', ':'], "").replace(' ', "_"),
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
        self.n += 1;
        let name = format!("{}_{:04}.wav", self.session, self.n);
        let mut g = wav::Recorder::create(&self.dir.join(&name))?;
        g.write(&ev.audio)?;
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
