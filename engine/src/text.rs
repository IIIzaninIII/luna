//! --text: writes what was said in each command, with ../stt, on a thread of its own: transcribing takes
//! about half a second, and the microphone, the wake word and the VAD must not wait for it.

use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use luna_common::json::text as json_text;
use luna_common::{round_to, send};
use luna_stt::{Pieces, Stt, Transcript};
use luna_vad::{Called, Cut, Event};

use crate::detector::RATE;
use crate::process;

enum Job {
    /// A piece of the command, and whether it is the last one.
    Piece { part: u32, start: u64, trigger: u64, called: Called, audio: Vec<i16>, last: bool },
    /// The command was given up (new trigger, no speech): its pieces are not part of the next one.
    Forget,
    /// Answers when everything sent before it is done.
    Sync(Sender<()>),
}

pub struct Writer {
    jobs: Sender<Job>,
}

impl Writer {
    /// Loads the model (a few seconds) and starts the thread. `eco`: the process is in EcoQoS, which is left
    /// while there is something to transcribe.
    pub fn start(env: &ort::environment::Environment, folder: &Path, options: luna_stt::Options, eco: bool) -> Result<Self, String> {
        let stt = Stt::open(env, folder, options)?;
        let (jobs, queue) = channel();
        std::thread::Builder::new()
            .name("text".into())
            .spawn(move || work(stt, queue, eco))
            .map_err(|e| format!("text thread: {e}"))?;
        Ok(Writer { jobs })
    }

    /// Queues what the event brings to transcribe. The line comes out on stdout when it is ready.
    pub fn event(&self, ev: Event) {
        let piece = |c: Cut, trigger, last| {
            Job::Piece { part: c.part, start: c.start, trigger, called: c.called, audio: c.audio, last }
        };
        let job = match ev {
            Event::Partial { trigger, cut } => piece(cut, trigger, false),
            Event::Command { trigger, cut: Some(cut), .. } => piece(cut, trigger, true),
            Event::Command { cut: None, .. } => Job::Forget,
            Event::FollowUp { .. } | Event::SpeechStart { .. } | Event::Dropped { .. } | Event::Joined { .. } => return,
        };
        let _ = self.jobs.send(job);
    }

    /// Waits for the texts still to come.
    pub fn wait(&self) {
        let (done, wait) = channel();
        if self.jobs.send(Job::Sync(done)).is_ok() {
            let _ = wait.recv();
        }
    }
}

fn work(mut stt: Stt, queue: Receiver<Job>, eco: bool) {
    let mut pieces = Pieces::default();
    for job in queue {
        match job {
            Job::Forget => pieces = Pieces::default(),
            Job::Sync(done) => {
                let _ = done.send(());
            }
            Job::Piece { part, start, trigger, called, audio, last } => {
                if eco {
                    process::set_eco(false);
                }
                let clock = Instant::now();
                let result = stt.transcribe(&audio);
                let ms = clock.elapsed().as_secs_f64() * 1e3;
                if eco {
                    process::set_eco(true);
                }
                let line = line(&mut pieces, part, last, (start, trigger, called), result, ms);
                // stdout is gone: the main thread finds out on its next line
                let _ = send(&line);
            }
        }
    }
}

/// What is said of a piece that starts and was triggered at `at`, and when "ei luna" was said. The last one speaks for all of
/// them: until then they are in `pieces`.
fn line(pieces: &mut Pieces, part: u32, last: bool, at: (u64, u64, Called), result: Result<Transcript, String>, ms: f64) -> String {
    let s = |pos: u64| round_to(pos as f64 / RATE as f64, 3);
    let mut line = format!(
        "{{\"transcript\": true, \"final\": {last}, \"part\": {part}, \"start_s\": {:?}, \"trigger_s\": {:?}{}",
        s(at.0),
        s(at.1),
        at.2.json()
    );
    let long = last && part > 1;
    match result {
        Ok(t) => {
            pieces.add(&t);
            line += &fields(&t, t.doubtful() && !long);
        }
        // one failure must not stop the assistant
        Err(e) => {
            pieces.failed += 1;
            line += &format!(", \"error\": {}", json_text(&e));
        }
    }
    line += &format!(", \"stt_ms\": {ms:.0}");
    if long {
        line += &whole(pieces);
    }
    if last {
        *pieces = Pieces::default();
    }
    line + "}"
}

/// What the last line of a long speech says about all of it.
fn whole(pieces: &Pieces) -> String {
    let mut out = format!(", \"full_text\": {}", json_text(&pieces.text()));
    if pieces.doubtful() {
        out += ", \"doubtful\": true";
    }
    if pieces.failed > 0 {
        out += &format!(", \"failed_parts\": {}", pieces.failed);
    }
    out
}

/// The same keys as `luna_stt --events`.
fn fields(t: &Transcript, doubtful: bool) -> String {
    let mut out = format!(", \"text\": {}, \"confidence\": {:?}", json_text(&t.text), round_to(t.confidence as f64, 3));
    if doubtful {
        out += ", \"doubtful\": true";
    }
    if !t.renamed.is_empty() {
        let names: Vec<String> = t
            .renamed
            .iter()
            .map(|r| format!("{{\"from\": {}, \"to\": {}, \"gain\": {:?}}}", json_text(&r.from), json_text(&r.to), round_to(r.gain as f64, 1)))
            .collect();
        out += &format!(", \"names\": [{}]", names.join(", "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use luna_stt::Renamed;

    #[test]
    fn keys_match_luna_stt() {
        let sure = Transcript { text: "Diga \"oi\".".into(), confidence: 0.9512, ..Default::default() };
        assert_eq!(fields(&sure, sure.doubtful()), r#", "text": "Diga \"oi\".", "confidence": 0.951"#);
        let named = Transcript {
            text: "Toca Djavan".into(),
            confidence: 0.5,
            renamed: vec![Renamed { from: "Javan".into(), to: "Djavan".into(), gain: -4.12 }],
            ..Default::default()
        };
        assert_eq!(
            fields(&named, named.doubtful()),
            r#", "text": "Toca Djavan", "confidence": 0.5, "doubtful": true, "names": [{"from": "Javan", "to": "Djavan", "gain": -4.1}]"#
        );
        let mut pieces = Pieces::default();
        pieces.add(&named);
        assert_eq!(whole(&pieces), r#", "full_text": "Toca Djavan", "doubtful": true"#);
        pieces.add(&sure);
        pieces.failed = 1;
        assert_eq!(whole(&pieces), r#", "full_text": "Toca Djavan Diga \"oi\".", "failed_parts": 1"#);
    }

    #[test]
    fn the_last_line_of_a_long_speech_speaks_for_all_of_it() {
        let noise = || Transcript { text: "Hum.".into(), confidence: 0.3, ..Default::default() };
        let sure = Transcript { text: "Era uma vez".into(), confidence: 0.9, ..Default::default() };
        let mut pieces = Pieces::default();
        let mut line = |part, last, result| line(&mut pieces, part, last, (16_000, 8_000, Called::First), result, 7.0);
        line(1, false, Ok(sure));
        assert_eq!(
            line(2, false, Err("x".into())),
            r#"{"transcript": true, "final": false, "part": 2, "start_s": 1.0, "trigger_s": 0.5, "error": "x", "stt_ms": 7}"#
        );
        // "Hum." alone would be doubtful, but there was a clear piece before it
        let end = line(3, true, Ok(noise()));
        let all = r#""confidence": 0.3, "stt_ms": 7, "full_text": "Era uma vez Hum.", "failed_parts": 1}"#;
        assert!(end.ends_with(all), "{end}");
        // and the next command starts from nothing
        let next = line(1, true, Ok(noise()));
        assert!(next.ends_with(r#""confidence": 0.3, "doubtful": true, "stt_ms": 7}"#), "{next}");
        let next = line(2, true, Ok(noise()));
        assert!(next.ends_with(r#""stt_ms": 7, "full_text": "Hum.", "doubtful": true}"#), "{next}");
        assert!(!next.contains("follow_up"));
        let follow_up = super::line(&mut Pieces::default(), 1, true, (16_000, 8_000, Called::Never), Ok(noise()), 7.0);
        assert!(follow_up.contains(r#""trigger_s": 0.5, "follow_up": true, "text": "Hum.""#), "{follow_up}");
    }
}
