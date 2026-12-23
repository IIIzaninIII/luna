//! --protocol: the audio on stdin, from another program.

use std::io::Read;
use std::time::{Duration, Instant};

use luna_common::onnx::environment;
use luna_common::{note, round_to, send};
use luna_vad as turno;

use crate::detector::RATE;
use crate::models::{new_comando, new_trigger};
use crate::options::Options;
use crate::output::{CommandOut, detection};
use crate::process;

/// Speaks the line protocol of the comparison harness's Python workers, whose JSON keys are
/// Portuguese and are kept as they are so the harness can read every engine the same way:
/// `{"pronto": true}` (ready), `{"det": true, "pos": .., "nota": ..}` (detection, score) and
/// `{"status": true, "ms_por_s": ..}` (ms of CPU per second of audio).
pub fn run(o: &Options) -> Result<(), String> {
    const BLOCK: usize = 320; // 20 ms, like the harness's workers
    if o.eco {
        if let Err(e) = process::economize() {
            note!("warning: {e}");
        }
    }
    let env = environment("luna_engine", o.ort.clone())?;
    let mut trigger = new_trigger(o, &env, true)?;
    let mut cmd = new_comando(o, &env)?;
    if o.eco {
        process::trim_memory();
    }
    // after the trim: the pages of the speech model must stay in memory
    let mut cmd_out = if cmd.is_some() { Some(CommandOut::new(o, &env, None)?) } else { None };
    send("{\"pronto\": true}")?;
    let mut input = std::io::stdin().lock();
    let mut bytes = [0u8; BLOCK * 2];
    let mut block = [0i16; BLOCK];
    let (mut pos, mut spent, mut spent_cmd) = (0u64, Duration::ZERO, Duration::ZERO);
    let mut next_status = 10 * RATE as u64;
    let ended = loop {
        if let Err(e) = input.read_exact(&mut bytes) {
            // the normal end leaves nothing to read, or an incomplete block
            break if e.kind() == std::io::ErrorKind::UnexpectedEof { Ok(()) } else { Err(format!("stdin: {e}")) };
        }
        for (s, b) in block.iter_mut().zip(bytes.chunks_exact(2)) {
            *s = i16::from_le_bytes([b[0], b[1]]);
        }
        pos += BLOCK as u64;
        let t0 = Instant::now();
        let (_, det) = trigger.process(&block)?;
        spent += t0.elapsed();
        if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
            let t1 = Instant::now();
            let evs = c.feed(&block)?;
            spent_cmd += t1.elapsed();
            for ev in evs {
                w.emit(ev)?;
            }
        }
        if let Some(d) = det {
            send(&detection(&d))?;
            if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
                let t1 = Instant::now();
                let evs = c.trigger(d.pos, d.repeated)?;
                spent_cmd += t1.elapsed();
                for ev in evs {
                    w.emit(ev)?;
                }
            }
        } else if let (Some(at), Some(c), Some(w)) = (trigger.too_soon, cmd.as_mut(), cmd_out.as_mut()) {
            for ev in c.trigger_too_soon(at)? {
                w.emit(ev)?;
            }
        }
        if pos >= next_status {
            next_status += 10 * RATE as u64;
            let secs = pos as f64 / RATE as f64;
            let ms = 1000.0 * spent.as_secs_f64() / secs;
            if cmd.is_some() {
                let mc = 1000.0 * spent_cmd.as_secs_f64() / secs;
                send(&format!("{{\"status\": true, \"ms_por_s\": {:?}, \"ms_por_s_comando\": {:?}}}", round_to(ms, 2), round_to(mc, 2)))?;
            } else {
                send(&format!("{{\"status\": true, \"ms_por_s\": {:?}}}", round_to(ms, 2)))?;
            }
        }
    };
    if let (Some(c), Some(w)) = (cmd.as_mut(), cmd_out.as_mut()) {
        if let Some(ev) = c.end(turno::Reason::End) {
            w.emit(ev)?;
        }
        w.finish();
    }
    ended
}
