//! --mic: the microphone, live.

use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use luna_common::onnx::environment;
use luna_common::{note, send};
use luna_vad::{resample, wav};

use crate::detector::{FRAME, RATE};
use crate::models::{new_cutter, new_trigger};
use crate::options::Options;
use crate::output::{CommandOut, detection};
use crate::{capture, mining, process};

/// --record: an error ends the recording, not the listening.
fn record(recorder: &mut Option<wav::Recorder>, block: &[i16]) {
    if let Some(Err(e)) = recorder.as_mut().map(|g| g.write(block)) {
        note!("{} --record stopped: {e}", process::now());
        *recorder = None;
    }
}

/// The audio has a gap here: the command in progress, if there is one, ends with what was already said.
fn lose(cmd: &mut Option<luna_vad::Cutter>, out: &mut Option<CommandOut>) -> Result<(), String> {
    if let (Some(c), Some(w)) = (cmd, out) {
        if let Some(ev) = c.end(luna_vad::Reason::Lost) {
            w.emit(ev)?;
        }
    }
    Ok(())
}

/// For how long a line of stdin asks to listen with no "ei luna".
fn follow_up(line: &str) -> Option<f32> {
    let wait_s = line.trim().strip_prefix("follow_up ")?.parse().ok()?;
    (0.0..=60.0).contains(&wait_s).then_some(wait_s)
}

/// What luna_brain asks on stdin. With nobody there, it only ends.
fn orders() -> Result<Receiver<f32>, String> {
    let (orders, queue) = channel();
    let read = move || {
        for line in std::io::stdin().lines().map_while(Result::ok) {
            match follow_up(&line) {
                Some(wait_s) if orders.send(wait_s).is_err() => return,
                Some(_) => {}
                None => note!("{} warning: a line on stdin that is not \"follow_up S\", up to 60; ignored", process::now()),
            }
        }
    };
    std::thread::Builder::new().name("orders".into()).spawn(read).map_err(|e| format!("orders thread: {e}"))?;
    Ok(queue)
}

/// Notices a microphone that gives nothing but zeros: on mute, or a headset that cuts the noise while nobody speaks.
#[derive(Default)]
struct Mute {
    seconds: f64,
    told: bool,
}

impl Mute {
    const MINUTES: u32 = 10;

    /// True once, after 10 min of zeros, and again only after sound came back.
    fn heard(&mut self, x: &[f32], rate: u32) -> bool {
        if x.iter().any(|&s| s != 0.0) {
            *self = Mute::default();
            return false;
        }
        self.seconds += x.len() as f64 / rate as f64;
        let tell = !self.told && self.seconds >= 60.0 * Mute::MINUTES as f64;
        self.told |= tell;
        tell
    }
}

pub fn run(o: &Options, selector: Option<capture::Selector>) -> Result<(), String> {
    // without --command it only shows or collects detections (--mine), and may run next to the assistant
    if o.command && !process::take_name("luna_engine_mic_command") {
        return Err("luna_engine --mic --command (or --text) is already running, and both would do every command".into());
    }
    if o.eco {
        if let Err(e) = process::economize() {
            note!("warning: {e}");
        }
    }
    let env = environment("luna_engine", o.ort.clone())?;
    let mut trigger = new_trigger(o, &env, false)?;
    let mut cmd = new_cutter(o, &env)?;
    let mut cmd_out = if cmd.is_some() { Some(CommandOut::new(o, &env, None)?) } else { None };
    let follow_ups = if cmd.is_some() { orders()? } else { channel().1 };
    note!("{} model {} loaded; threshold {}", process::now(), o.model.display(), o.threshold);
    let mut audio16 = Vec::with_capacity(2 * FRAME);
    let mut block: Vec<i16> = Vec::with_capacity(2 * FRAME);
    let (mut glitches, mut last_warning) = (0u64, None);
    let (mut dropped, mut told, mut last_dropped) = (0f64, 0f64, None);
    let mut selector = selector.unwrap_or(capture::Selector::Default);
    let (mut mute, mut heard_last) = (Mute::default(), None);
    let (mut to_record, mut recorder) = (o.record.as_ref(), None);
    let mut miner = match &o.mine {
        Some(p) => {
            note!("{} mining into {} (saves scores >= {})", process::now(), p.display(), o.collect);
            Some(mining::Miner::new(p, o.collect, o.threshold, &o.model)?)
        }
        None => None,
    };
    loop {
        let mut cap = match capture::open(&selector) {
            Ok(c) => c,
            Err(e) if capture::no_such_index(&selector) => return Err(e),
            Err(e) => {
                note!("{} microphone unavailable: {e}; retrying in 5 s", process::now());
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        };
        note!("{} listening: {} ({} Hz, {} channel(s))", process::now(), cap.name, cap.rate, cap.channels);
        if let Some(doubt) = &cap.doubt {
            note!("{} warning: {doubt}", process::now());
        }
        if let (false, Some(id)) = (matches!(selector, capture::Selector::Default), &cap.id) {
            selector = capture::Selector::Id(id.clone(), cap.name.clone());
        }
        if heard_last.replace(cap.name.clone()).is_some_and(|last| last != cap.name) {
            mute = Mute::default(); // another microphone, with minutes of its own
        }
        // only now: a microphone that does not open must not leave an empty file, in the way of the next try
        if let Some(file) = to_record.take() {
            recorder = Some(wav::Recorder::create(file).map_err(|e| format!("--record: {e}"))?);
        }
        let mut res = (cap.rate as usize != RATE).then(|| resample::Resampler::new(cap.rate));
        trigger.reset();
        follow_ups.try_iter().for_each(drop); // from when there was no microphone
        let (mut window_max, mut window_samples) = (0f32, 0usize);
        let mut samples_since_open = 0usize;
        loop {
            // at most every 10 s, but what was lost in between is told too
            if dropped > told && last_dropped.is_none_or(|t: Instant| t.elapsed() >= Duration::from_secs(10)) {
                note!(
                    "{} audio lost: the engine was held up for more than 5 s, by other programs or by text \
                     selected in its window; total: {dropped:.1} s",
                    process::now()
                );
                (told, last_dropped) = (dropped, Some(Instant::now()));
            }
            match cap.inbox.next(Duration::from_secs(5)) {
                Ok(capture::Message::Audio(x)) => {
                    if mute.heard(&x, cap.rate) {
                        note!(
                            "{} only digital silence from {} for {} min: normal in a headset that cuts the noise while \
                             nobody speaks; if somebody spoke, see if the microphone is on mute",
                            process::now(),
                            cap.name,
                            Mute::MINUTES
                        );
                    }
                    audio16.clear();
                    match res.as_mut() {
                        Some(r) => r.process(&x, &mut audio16),
                        None => audio16.extend_from_slice(&x),
                    }
                    block.clear();
                    block.extend(audio16.iter().map(|&v| resample::to_i16(v)));
                    let (score, det) = trigger.process(&block)?;
                    record(&mut recorder, &block);
                    if let Some(Err(e)) = miner.as_mut().map(|m| m.feed(&block, score)) {
                        note!("{} --mine could not write: {e}", process::now());
                    }
                    // 2 s after opening the microphone, give back the pages used only while loading
                    // (model, ORT, WASAPI): the working set drops from ~46 to ~19 MB and stays there.
                    // Not with --text: the 3 GB of the speech model would leave memory too
                    if samples_since_open < 2 * RATE {
                        samples_since_open += block.len();
                        if samples_since_open >= 2 * RATE && o.eco && !o.text {
                            process::trim_memory();
                        }
                    }
                    if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
                        let mut events = c.feed(&block)?;
                        if let Some(wait_s) = follow_ups.try_iter().last() {
                            events.extend(c.follow_up(wait_s)?);
                        }
                        for ev in events {
                            w.emit(ev)?;
                        }
                    }
                    if let Some(d) = det {
                        if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
                            send(&detection(&d))?; // here stdout is for JSON lines
                            for ev in c.trigger(d.pos, d.repeated)? {
                                w.emit(ev)?;
                            }
                        } else {
                            let t = d.pos as f64 / RATE as f64;
                            send(&format!("{} detection score={:.2} (t={t:.2} s)", process::now(), d.score))?;
                        }
                    } else if let (Some(at), Some(c), Some(w)) = (trigger.too_soon, cmd.as_mut(), cmd_out.as_mut()) {
                        for ev in c.trigger_too_soon(at)? {
                            w.emit(ev)?;
                        }
                    }
                    if o.verbose {
                        window_max = window_max.max(score);
                        window_samples += block.len();
                        if window_samples >= 10 * RATE {
                            note!("{} max score 10 s: {:.3} (glitches: {glitches})", process::now(), window_max);
                            (window_max, window_samples) = (0.0, 0);
                        }
                    }
                }
                Ok(capture::Message::Dropped(n)) => dropped += n as f64 / cap.rate as f64,
                Ok(capture::Message::Stopped(ms)) => {
                    let s = ms as f64 / 1000.0;
                    note!("{} no audio for {s:.0} s (the computer was asleep?); listening again", process::now());
                    lose(&mut cmd, &mut cmd_out)?;
                    res = (cap.rate as usize != RATE).then(|| resample::Resampler::new(cap.rate));
                    trigger.reset();
                }
                Ok(capture::Message::Glitch) => {
                    glitches += 1;
                    if last_warning.is_none_or(|t: Instant| t.elapsed() >= Duration::from_secs(60)) {
                        note!("{} audio glitch (WASAPI discontinuity); total: {glitches}", process::now());
                        last_warning = Some(Instant::now());
                    }
                }
                Ok(capture::Message::Error(e)) => {
                    note!("{} capture error: {e}; reopening", process::now());
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    note!("{} no audio for 5 s; reopening", process::now());
                    break;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        lose(&mut cmd, &mut cmd_out)?;
        drop(cap);
        std::thread::sleep(Duration::from_secs(2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_silent_microphone_is_told_once_until_sound_comes_back() {
        let mut mute = Mute::default();
        let mut minutes = |n, value: f32| (0..n).filter(|_| mute.heard(&[value; 6000], 100)).count();
        assert_eq!(minutes(9, 0.0), 0);
        assert_eq!(minutes(1, 0.0), 1);
        assert_eq!(minutes(100, 0.0), 0);
        assert_eq!(minutes(1, 1e-6), 0);
        assert_eq!(minutes(9, 0.0), 0);
        assert_eq!(minutes(20, 0.0), 1);
    }

    #[test]
    fn the_orders_of_stdin() {
        assert_eq!((follow_up("follow_up 5"), follow_up("follow_up 2.5\r")), (Some(5.0), Some(2.5)));
        for line in ["", "follow_up", "follow_up -1", "follow_up 61", "follow_up NaN", "follow_up x", "ei luna 5"] {
            assert_eq!(follow_up(line), None, "{line}");
        }
    }

    #[test]
    fn a_failure_ends_only_the_recording() {
        let path = std::env::temp_dir().join(format!("luna_record_{}.wav", std::process::id()));
        let mut recorder = Some(wav::Recorder::create(&path).unwrap());
        record(&mut recorder, &[1; 160]);
        assert!(recorder.is_some());
        let other = std::fs::File::open(&path).unwrap();
        other.lock().unwrap(); // as another program could: writing to the file is now an error
        record(&mut recorder, &[2; 160]);
        assert!(recorder.is_none());
        drop(other);
        assert_eq!(wav::read(&path).unwrap().0, [1; 160]);
        std::fs::remove_file(path).unwrap();
    }
}
