//! What goes out: the lines on stdout, the command WAVs and, with --texto, what was said.

use luna_common::{note, round_to, send};
use luna_vad::lines::Lines;
use luna_vad::{Cut, Event, wav};
use ort::environment::Environment;

use crate::detector::{Detection, RATE};
use crate::models::{read_names, stt_folder};
use crate::options::Options;
use crate::{process, text};

/// The JSON line of a detection.
pub fn detection(d: &Detection) -> String {
    format!("{{\"det\": true, \"pos\": {}, \"nota\": {:?}}}", d.pos, round_to(d.score as f64, 2))
}

/// Where the --comando events go: a line on stdout and, with --texto, the thread that writes what was said.
pub struct CommandOut {
    lines: Lines,
    /// --texto
    text: Option<text::Writer>,
}

impl CommandOut {
    /// `stem` (--wav): names the WAVs after the input file and the position (reproducible); otherwise, the time.
    pub fn new(o: &Options, env: &Environment, stem: Option<String>) -> Result<Self, String> {
        let folder = o.out_dir.as_ref().map(|d| wav::Folder::open(d, o.keep)).transpose()?;
        let text = if o.texto {
            let options = luna_stt::Options { names: read_names(o)?, ..Default::default() };
            let eco = o.eco && stem.is_none(); // --wav never calls economize()
            let model = stt_folder(&o.stt_model);
            if !model.is_dir() {
                let name = o.stt_model.display();
                return Err(format!("speech model not found: {name} (install.ps1 -Model {name} downloads it)"));
            }
            Some(text::Writer::start(env, &model, options, eco)?)
        } else {
            None
        };
        let name = move |c: &Cut| match &stem {
            Some(st) => format!("{st}_{:07}ms", c.start * 1000 / RATE as u64),
            None => process::stamp(),
        };
        let lines = Lines::new(folder, name, |text| note!("{} {text}", process::now()));
        Ok(CommandOut { lines, text })
    }

    /// The event's line, and then its audio to the text thread.
    pub fn emit(&mut self, ev: Event) -> Result<(), String> {
        send(&self.lines.line(&ev))?;
        if let Some(t) = &self.text {
            t.event(ev);
        }
        Ok(())
    }

    /// Waits for the texts still to come (--texto).
    pub fn finish(&self) {
        if let Some(t) = &self.text {
            t.wait();
        }
    }
}
