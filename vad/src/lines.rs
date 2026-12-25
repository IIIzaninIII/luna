//! The events as JSON lines, and the command WAVs they name.

use luna_common::json::text as json_text;
use luna_common::round_to;

use crate::{Cut, Event, RATE, wav};

/// Turns events into JSON lines and writes the command WAVs.
pub struct Lines {
    folder: Option<wav::Folder>,
    /// The name of a piece's WAV, without the extension.
    name: Box<dyn Fn(&Cut) -> String>,
    /// Tells the user what went wrong.
    warn: fn(&str),
    /// The last WAV could not be written, and the user already knows.
    failing: bool,
}

impl Lines {
    /// With no folder, no WAV is written.
    pub fn new(folder: Option<wav::Folder>, name: impl Fn(&Cut) -> String + 'static, warn: fn(&str)) -> Self {
        Lines { folder, name: Box::new(name), warn, failing: false }
    }

    /// The event's line. Writes its WAV, if it has one.
    pub fn line(&mut self, ev: &Event) -> String {
        let s = |pos: u64| round_to(pos as f64 / RATE as f64, 3);
        match *ev {
            Event::FollowUp { at } => format!("{{\"follow_up_open\": true, \"t\": {:?}}}", s(at)),
            Event::SpeechStart { at } => format!("{{\"speech_start\": true, \"t\": {:?}}}", s(at)),
            Event::Dropped { start, end } => {
                format!("{{\"short_waiting\": true, \"start_s\": {:?}, \"end_s\": {:?}}}", s(start), s(end))
            }
            Event::Joined { at } => format!("{{\"trigger_in_command\": true, \"t\": {:?}}}", s(at)),
            Event::Command { reason, trigger, cut: None } => {
                format!("{{\"command\": true, \"reason\": \"{}\", \"trigger_s\": {:?}}}", reason.name(), s(trigger))
            }
            Event::Partial { trigger, cut: ref c } => {
                let wav = self.save(c);
                format!(
                    "{{\"partial\": true, \"part\": {}, \"start_s\": {:?}, \"end_s\": {:?}, \"dur_s\": {:?}, \"trigger_s\": {:?}, {wav}}}",
                    c.part,
                    s(c.start),
                    s(c.end),
                    round_to((c.end - c.start) as f64 / RATE as f64, 3),
                    s(trigger)
                )
            }
            Event::Command { reason, trigger, cut: Some(ref c) } => {
                let wav = self.save(c);
                let st = c.smart_turn.map_or("null".to_string(), |p| format!("{:?}", round_to(p as f64, 3)));
                format!(
                    "{{\"command\": true, \"part\": {}, \"start_s\": {:?}, \"end_s\": {:?}, \"dur_s\": {:?}, \"decision_s\": {:?}, \"reason\": \"{}\", \"smart_turn\": {st}, \"trigger_s\": {:?}{}, {wav}}}",
                    c.part,
                    s(c.start),
                    s(c.end),
                    round_to((c.end - c.start) as f64 / RATE as f64, 3),
                    s(c.decision),
                    reason.name(),
                    s(trigger),
                    c.called.json()
                )
            }
        }
    }

    /// Writes the piece's WAV (when there is an --out folder) and returns what the line says about it. A WAV that
    /// cannot be written must not stop the assistant: --text does not even need it.
    fn save(&mut self, c: &Cut) -> String {
        let Some(folder) = &mut self.folder else { return "\"wav\": null".into() };
        match folder.save(&(self.name)(c), c.part, &c.audio) {
            Ok(path) => {
                self.failing = false;
                format!("\"wav\": {}", json_text(&path.to_string_lossy()))
            }
            Err(e) => {
                if !self.failing {
                    (self.warn)(&format!("the command WAVs cannot be written: {e}"));
                    self.failing = true;
                }
                format!("\"wav\": null, \"error\": {}", json_text(&e))
            }
        }
    }
}
