//! --wav: a file, offline.

use std::path::Path;
use std::time::{Duration, Instant};

use luna_common::json::text as json_text;
use luna_common::onnx::environment;
use luna_common::{note, round_to, send};
use luna_vad::{resample, wav};
use ort::environment::Environment;

use crate::detector::{Detector, FRAME, RATE};
use crate::models::{new_cutter, new_detector, new_trigger};
use crate::options::Options;
use crate::output::{CommandOut, detection};
use crate::mining;

/// Thresholds at which --wav mode lists detections in the JSON.
const THRESHOLDS: [f64; 10] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];

/// How long --follow-up-at listens, as luna_brain asks.
const FOLLOW_UP_S: f32 = 5.0;

/// Detections: score >= threshold and >= 2 s since the last one.
fn detections(times: &[f64], scores: &[f32], threshold: f64) -> Vec<f64> {
    let (mut out, mut last) = (Vec::new(), -1e9f64);
    for (t, &n) in times.iter().zip(scores) {
        if n as f64 >= threshold && t - last >= 2.0 {
            out.push(round_to(*t, 2));
            last = *t;
        }
    }
    out
}

fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let (i, frac) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < s.len() { s[i] + (s[i + 1] - s[i]) * frac } else { s[i] }
}

pub fn run(o: &Options, file: &Path) -> Result<(), String> {
    let (mut audio, rate) = wav::read(file)?;
    if rate as usize != RATE {
        // same path as the microphone: float, resampler in 80 ms blocks, back to int16
        let mut r = resample::Resampler::new(rate);
        let x: Vec<f32> = audio.iter().map(|&s| s as f32 / 32768.0).collect();
        let mut y = Vec::with_capacity(audio.len() * RATE / rate as usize + FRAME);
        for block in x.chunks((rate as usize * 80 / 1000).max(1)) {
            r.process(block, &mut y);
        }
        audio = y.into_iter().map(resample::to_i16).collect();
        note!("(resampled from {rate} Hz to 16 kHz)");
    }
    let env = environment("luna_engine", o.ort.clone())?;
    if o.command {
        return wav_command_mode(o, &env, file, audio);
    }
    let mut det = new_detector(o, &env)?;
    let mut miner = match &o.mine {
        Some(p) => Some(mining::Miner::new(p, o.collect, o.threshold, &o.model)?),
        None => None,
    };
    let mut frame = vec![0f32; FRAME];
    let (mut scores, mut times) = (Vec::new(), Vec::new());
    let mut spent = Duration::ZERO;
    let mut i = 0;
    while i + FRAME <= audio.len() {
        for (d, &s) in frame.iter_mut().zip(&audio[i..i + FRAME]) {
            *d = s as f32 / 32768.0;
        }
        let t0 = Instant::now();
        let score = det.feed(&frame)?;
        scores.push(score);
        spent += t0.elapsed();
        if let Some(m) = miner.as_mut() {
            m.feed(&audio[i..i + FRAME], score)?;
        }
        times.push((i + FRAME) as f64 / RATE as f64);
        i += FRAME;
    }
    if scores.is_empty() {
        return Err("audio shorter than 80 ms".into());
    }
    if let Some(m) = miner.as_mut() {
        m.finish()?;
    }
    let dur = audio.len() as f64 / RATE as f64;
    let ms_per_s = round_to(1000.0 * spent.as_secs_f64() / dur, 2);
    let v: Vec<f64> = scores.iter().map(|&n| n as f64).collect();
    let (mut imax, mut max) = (0, f64::MIN);
    for (k, &x) in v.iter().enumerate() {
        if x > max {
            (imax, max) = (k, x);
        }
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let p99 = percentile(&v, 99.0);
    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let dets = detections(&times, &scores, o.threshold as f64);
    send(&format!(
        "luna_engine {name}: max={:.4} at {:.2} s; {} detection(s) @{}: {:?} ({ms_per_s} ms/s)",
        max, times[imax], dets.len(), o.threshold, dets
    ))?;
    if let Some((f, n)) = det.standard_usage() {
        send(&format!("  cascade: standard awake {:.1}% of the time, {n} wake(s)", 100.0 * f))?;
    }

    if let Some(out) = &o.json {
        let mut j = String::new();
        j.push_str(&format!(
            "{{\"engine\": \"luna_engine\", \"model\": {}, \"results\": [{{\"file\": {}, \"duration_s\": {:?}, \"ms_per_s\": {:?}, \"score\": {{\"max\": {:?}, \"mean\": {:?}, \"p99\": {:?}, \"t_max\": {:?}, \"detections\": {{",
            json_text(&o.model.to_string_lossy()),
            json_text(&name),
            round_to(dur, 1),
            ms_per_s,
            round_to(max, 4),
            round_to(mean, 4),
            round_to(p99, 4),
            round_to(times[imax], 2)
        ));
        let parts: Vec<String> = THRESHOLDS
            .iter()
            .map(|&l| format!("\"{l:?}\": {:?}", detections(&times, &scores, l)))
            .collect();
        j.push_str(&parts.join(", "));
        j.push_str("}}, \"scores\": [");
        let ns: Vec<String> = scores.iter().map(|n| format!("{n:?}")).collect();
        j.push_str(&ns.join(", "));
        j.push_str("]}]}\n");
        std::fs::write(out, j).map_err(|e| format!("write {}: {e}", out.display()))?;
    }
    Ok(())
}

/// --wav --command: the same path as --protocol (20 ms blocks, strict 2 s interval), with JSON lines
/// on stdout and a summary at the end. LUNA_DUMP_VAD=file writes the VAD probabilities (float32).
fn wav_command_mode(o: &Options, env: &Environment, file: &Path, mut audio: Vec<i16>) -> Result<(), String> {
    const BLOCK: usize = 320;
    let trim = (o.trim_end_ms as usize * RATE / 1000).min(audio.len());
    audio.truncate(audio.len() - trim);
    audio.extend(std::iter::repeat_n(0i16, (o.tail_s.max(0.0) * RATE as f32) as usize));
    let mut trigger = if o.no_trigger { None } else { Some(new_trigger(o, env, true)?) };
    let mut cmd = new_cutter(o, env)?.ok_or("--command missing")?;
    let dump = std::env::var_os("LUNA_DUMP_VAD");
    if dump.is_some() {
        cmd.trace_vad();
    }
    let stem = file.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out = CommandOut::new(o, env, Some(stem))?;
    let (mut spent_wake, mut spent_cmd) = (Duration::ZERO, Duration::ZERO);
    let mut follow_ups = o.follow_up_at.iter().peekable();
    if o.no_trigger {
        for ev in cmd.trigger(0, false)? {
            out.emit(ev)?;
        }
    }
    for block in audio.chunks_exact(BLOCK) {
        let t0 = Instant::now();
        let det = match trigger.as_mut() {
            Some(t) => t.process(block)?.1,
            None => None,
        };
        let t1 = Instant::now();
        spent_wake += t1 - t0;
        // the protocol's order: the events of this block, the detection, then what it started
        let mut evs = cmd.feed(block)?;
        while follow_ups.next_if(|&&at| cmd.pos as f64 >= at as f64 * RATE as f64).is_some() {
            evs.extend(cmd.follow_up(FOLLOW_UP_S)?);
        }
        let started = match &det {
            Some(d) => cmd.trigger(d.pos, d.repeated)?,
            None => match trigger.as_ref().and_then(|t| t.too_soon) {
                Some(pos) => cmd.trigger_too_soon(pos)?,
                None => Vec::new(),
            },
        };
        spent_cmd += t1.elapsed();
        for ev in evs {
            out.emit(ev)?;
        }
        if let Some(d) = det {
            send(&detection(&d))?;
        }
        for ev in started {
            out.emit(ev)?;
        }
        out.finish(); // offline the audio does not wait: the text goes right after its command
    }
    if let Some(ev) = cmd.end(luna_vad::Reason::End) {
        out.emit(ev)?;
        out.finish();
    }
    let dur = audio.len() as f64 / RATE as f64;
    let (calls, skipped) = cmd.vad_counts();
    let asks = cmd.turn_asks.max(1);
    send(&format!(
        "{{\"summary\": true, \"dur_s\": {:?}, \"ms_per_s_trigger\": {:?}, \"ms_per_s_command\": {:?}, \"vad_calls\": {calls}, \"vad_skipped\": {skipped}, \"turn_asks\": {}, \"ms_per_ask\": {:?}}}",
        round_to(dur, 2),
        round_to(1000.0 * spent_wake.as_secs_f64() / dur, 2),
        round_to(1000.0 * spent_cmd.as_secs_f64() / dur, 2),
        cmd.turn_asks,
        round_to(1000.0 * cmd.turn_spent.as_secs_f64() / asks as f64, 1)
    ))?;
    if let (Some(path), Some(trace)) = (dump, cmd.take_vad_trace()) {
        let bytes: Vec<u8> = trace.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes).map_err(|e| format!("LUNA_DUMP_VAD: {e}"))?;
    }
    Ok(())
}
