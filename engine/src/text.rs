//! --texto: writes what was said in each command, with luna-stt, on a thread of its own: transcribing takes
//! about half a second, and the microphone, the wake word and the VAD must not wait for it.

use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use luna_stt::Stt;
use luna_vad::{Cut, Event};

use crate::{RATE, json_text, process, round_to, send};

enum Job {
    /// A piece of the command, and whether it is the last one.
    Piece { part: u32, start: u64, trigger: u64, audio: Vec<i16>, last: bool },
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
        let piece = |c: Cut, trigger, last| Job::Piece { part: c.part, start: c.start, trigger, audio: c.audio, last };
        let job = match ev {
            Event::Partial { trigger, cut } => piece(cut, trigger, false),
            Event::Command { trigger, cut: Some(cut), .. } => piece(cut, trigger, true),
            Event::Command { cut: None, .. } => Job::Forget,
            Event::SpeechStart { .. } | Event::Dropped { .. } => return,
        };
        let _ = self.jobs.send(job);
    }

    /// The microphone dropped in the middle of a command.
    pub fn forget(&self) {
        let _ = self.jobs.send(Job::Forget);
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
    let mut before: Vec<String> = Vec::new();
    for job in queue {
        match job {
            Job::Forget => before.clear(),
            Job::Sync(done) => {
                let _ = done.send(());
            }
            Job::Piece { part, start, trigger, audio, last } => {
                if eco {
                    process::set_eco(false);
                }
                let clock = Instant::now();
                let result = stt.transcribe(&audio);
                let ms = clock.elapsed().as_secs_f64() * 1e3;
                if eco {
                    process::set_eco(true);
                }
                let s = |pos: u64| round_to(pos as f64 / RATE as f64, 3);
                let mut line = format!(
                    "{{\"transcricao\": true, \"final\": {last}, \"parte\": {part}, \"inicio_s\": {:?}, \"gatilho_s\": {:?}",
                    s(start),
                    s(trigger)
                );
                match result {
                    Ok(t) => {
                        line += &fields(&t);
                        if !t.text.is_empty() {
                            before.push(t.text);
                        }
                    }
                    // one failure must not stop the assistant
                    Err(e) => line += &format!(", \"erro\": {}", json_text(&e)),
                }
                line += &format!(", \"stt_ms\": {ms:.0}");
                if last {
                    if part > 1 {
                        line += &format!(", \"texto_completo\": {}", json_text(&before.join(" ")));
                    }
                    before.clear();
                }
                line.push('}');
                // stdout is gone: the main thread finds out on its next line
                let _ = send(&line);
            }
        }
    }
}

/// The same keys as `luna_stt --events`.
fn fields(t: &luna_stt::Transcript) -> String {
    let mut out = format!(", \"texto\": {}, \"confianca\": {:?}", json_text(&t.text), round_to(t.confidence as f64, 3));
    if t.doubtful() {
        out += ", \"duvidoso\": true";
    }
    if !t.renamed.is_empty() {
        let names: Vec<String> = t
            .renamed
            .iter()
            .map(|r| format!("{{\"de\": {}, \"para\": {}, \"ganho\": {:?}}}", json_text(&r.from), json_text(&r.to), round_to(r.gain as f64, 1)))
            .collect();
        out += &format!(", \"nomes\": [{}]", names.join(", "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use luna_stt::{Renamed, Transcript};

    #[test]
    fn keys_match_luna_stt() {
        let sure = Transcript { text: "Diga \"oi\".".into(), confidence: 0.9512, renamed: vec![] };
        assert_eq!(fields(&sure), r#", "texto": "Diga \"oi\".", "confianca": 0.951"#);
        let named = Transcript {
            text: "Toca Djavan".into(),
            confidence: 0.5,
            renamed: vec![Renamed { from: "Javan".into(), to: "Djavan".into(), gain: -4.12 }],
        };
        assert_eq!(
            fields(&named),
            r#", "texto": "Toca Djavan", "confianca": 0.5, "duvidoso": true, "nomes": [{"de": "Javan", "para": "Djavan", "ganho": -4.1}]"#
        );
    }
}
