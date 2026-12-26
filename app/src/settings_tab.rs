//! The tab of the settings: settings.json and names.txt.

use std::sync::OnceLock;
use std::sync::mpsc::{Receiver, Sender, channel};

use eframe::egui::{self, Align, Button, ComboBox, DragValue, Layout, RichText, TextEdit, Ui};
use luna_common::llms::{self, LLMS};
use std::path::Path;
use luna_common::settings::{self, AUTO, Kind, is_list, number};
use serde_json::Value;

use crate::App;
use crate::models::{MODELS, installed};
use crate::texts::{self, Language};

type List = (Sender<Vec<String>>, egui::Context);

/// The list comes from another thread: the one of the window has COM in a mode that cpal does not take. It is one thread
/// for all the lists, and it never ends: cpal keeps an object of the first one, which is no good after its thread ends.
pub fn list_microphones(ctx: egui::Context) -> Receiver<Vec<String>> {
    use cpal::traits::{DeviceTrait, HostTrait};
    static ASK: OnceLock<Sender<List>> = OnceLock::new();
    let ask = ASK.get_or_init(|| {
        let (ask, asked) = channel::<List>();
        std::thread::spawn(move || {
            for (send, ctx) in asked {
                let devices = cpal::default_host().input_devices().map(Iterator::collect::<Vec<_>>).unwrap_or_default();
                let _ = send.send(devices.iter().filter_map(|d| Some(d.description().ok()?.name().to_string())).collect());
                ctx.request_repaint();
            }
        });
        ask
    });
    let (send, list) = channel();
    let _ = ask.send((send, ctx));
    list
}

/// ms, s, dB or nothing, from the name of the option.
fn unit(key: &str) -> &'static str {
    match key.rsplit('-').next() {
        Some("ms") => " ms",
        Some("s") => " s",
        Some("db") => " dB",
        Some("min") => " min",
        Some("gb") => " GB",
        Some("mbps") => " Mb/s",
        _ => "",
    }
}

impl App {
    pub fn settings(&mut self, ui: &mut Ui) {
        for (en, pt, keys) in texts::MAIN {
            ui.heading(self.say(en, pt));
            ui.add_space(4.0);
            keys.iter().for_each(|key| self.setting(ui, key));
            ui.separator();
        }
        self.names(ui);
        ui.separator();
        self.spotify(ui);
        ui.separator();
        let title = RichText::new(self.say("Advanced", "Avançado")).heading();
        ui.collapsing(title, |ui| {
            let why = self.say(
                "The defaults were chosen by measuring. Change one at a time.",
                "Os padrões foram escolhidos com medições. Mude um de cada vez.",
            );
            ui.label(RichText::new(why).weak());
            ui.add_space(6.0);
            texts::ADVANCED.iter().for_each(|key| self.setting(ui, key));
        });
    }

    fn setting(&mut self, ui: &mut Ui, key: &'static str) {
        let kind = &settings::all().find(|(k, _)| *k == key).unwrap().1;
        let [en, en_help, pt, pt_help] = texts::of(key).unwrap();
        let (label, help) = (self.say(en, pt), self.say(en_help, pt_help));
        let needed = match key {
            "stt-model" | "persona" | "llm" | "llm-idle-min" => self.state.flag("text"),
            "llm-memory-gb" => self.state.flag("text") && self.state.text("llm") == AUTO,
            "keep" | "out" => !self.state.flag("no-wav"),
            _ => true,
        };
        ui.add_enabled_ui(needed, |ui| {
            ui.horizontal(|ui| {
                let name = ui.label(label);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let changed = self.state.values[key] != kind.default();
                    let back = Button::new(self.say("default", "padrão")).small();
                    let hint = self.say("Back to the default", "Voltar ao padrão");
                    if ui.add_visible(changed, back).on_hover_text(hint).clicked() {
                        self.state.values.insert(key.into(), kind.default());
                    }
                    self.value(ui, key, kind).labelled_by(name.id);
                });
            });
            if !help.is_empty() {
                ui.label(RichText::new(help).size(12.5).weak());
            }
        });
        ui.add_space(6.0);
    }

    fn value(&mut self, ui: &mut Ui, key: &'static str, kind: &Kind) -> egui::Response {
        match key {
            "mic" => return self.microphone(ui),
            "stt-model" => return self.model(ui),
            "llm" => return self.llm(ui),
            "persona" => return self.persona(ui),
            _ => {}
        }
        let comma = self.lang == Language::Portuguese;
        let value = self.state.values.get_mut(key).unwrap();
        match *kind {
            Kind::Flag(_) => {
                // the options say what to turn off, and the window what is on
                let not = key.starts_with("no-");
                let mut on = value.as_bool().unwrap_or_default() != not;
                let r = ui.checkbox(&mut on, "");
                *value = (on != not).into();
                r
            }
            Kind::Number(_, from, to, step) => {
                let mut n = value.as_f64().unwrap_or_default();
                let places = if step < 0.1 { 2 } else { usize::from(step < 1.0) };
                let drag = DragValue::new(&mut n)
                    .range(from..=to)
                    .clamp_existing_to_range(false)
                    .speed(step / 2.0)
                    .max_decimals(places)
                    .suffix(unit(key))
                    .custom_formatter(move |n, _| {
                        // no rounding of what someone wrote in the file with more places
                        let text = n.to_string();
                        if comma { text.replace('.', ",") } else { text }
                    })
                    .custom_parser(|s| s.trim().trim_end_matches(|c: char| c.is_alphabetic()).trim().replace(',', ".").parse().ok());
                let r = ui.add_sized([90.0, 22.0], drag);
                if r.changed() {
                    let m = 10f64.powi(places as i32);
                    *value = number((n * m).round() / m);
                }
                r
            }
            Kind::Text(_) | Kind::List(_) | Kind::Choice(..) => {
                let mut text = value.as_str().unwrap_or_default().to_string();
                let wrong = matches!(kind, Kind::List(_)) && !is_list(&text);
                let color = wrong.then_some(ui.visuals().error_fg_color);
                let r = ui.add(TextEdit::singleline(&mut text).desired_width(180.0).text_color_opt(color));
                *value = Value::from(text);
                r
            }
        }
    }

    fn microphone(&mut self, ui: &mut Ui) -> egui::Response {
        let default = self.say("Windows default", "Padrão do Windows");
        if ui.button(self.say("Refresh", "Atualizar")).clicked() {
            self.listing = Some(list_microphones(ui.ctx().clone()));
        }
        let mut mic = self.state.text("mic").to_string();
        let shown = if mic.is_empty() { default } else { &mic }.to_string();
        let r = ComboBox::from_id_salt("mic").width(280.0).truncate().selected_text(shown).show_ui(ui, |ui| {
            ui.selectable_value(&mut mic, String::new(), default);
            for name in &self.mics {
                ui.selectable_value(&mut mic, name.clone(), name);
            }
        });
        self.state.values.insert("mic".into(), mic.into());
        r.response
    }

    fn model(&mut self, ui: &mut Ui) -> egui::Response {
        let missing = self.say("not installed", "não instalado");
        let mut model = self.state.text("stt-model").to_string();
        let title = |name: &str| {
            if installed(&self.home, name) { name.to_string() } else { format!("{name} ({missing})") }
        };
        let mut names: Vec<String> = MODELS.iter().map(|m| m.name.into()).collect();
        names.extend(self.state.models.iter().filter(|m| !names.contains(m)).cloned().collect::<Vec<_>>());
        let r = ComboBox::from_id_salt("model").width(280.0).selected_text(title(&model)).show_ui(ui, |ui| {
            for name in names {
                let text = title(&name);
                ui.selectable_value(&mut model, name, text);
            }
        });
        self.state.values.insert("stt-model".into(), model.into());
        r.response
    }

    fn llm(&mut self, ui: &mut Ui) -> egui::Response {
        let (auto, missing) = (self.say("Automatic", "Automático"), self.say("not installed", "não instalado"));
        let mut model = self.state.text("llm").to_string();
        let own = self.own_llms();
        let title = |name: &str| match LLMS.iter().find(|m| m.name == name) {
            Some(m) if m.installed(&self.home) => m.title.to_string(),
            Some(m) => format!("{} ({missing})", m.title),
            None if name == AUTO => auto.into(),
            None if Path::new(name).is_file() => llms::title(name).into(),
            None if Path::new(name).is_absolute() => format!("{} ({missing})", llms::title(name)),
            None => format!("{name} ({missing})"),
        };
        let r = ComboBox::from_id_salt("llm").width(280.0).selected_text(title(&model)).show_ui(ui, |ui| {
            for name in [AUTO].into_iter().chain(LLMS.iter().map(|m| m.name)).chain(own.iter().map(String::as_str)) {
                let text = title(name);
                ui.selectable_value(&mut model, name.into(), text);
            }
        });
        self.state.values.insert("llm".into(), model.into());
        r.response
    }

    fn persona(&mut self, ui: &mut Ui) -> egui::Response {
        let mut persona = self.state.text("persona").to_string();
        let title = |key: &str| texts::PERSONAS.iter().find(|p| p.0 == key).map_or("", |p| self.say(p.1, p.2));
        let r = ComboBox::from_id_salt("persona").width(280.0).selected_text(title(&persona)).show_ui(ui, |ui| {
            for (key, ..) in texts::PERSONAS {
                ui.selectable_value(&mut persona, key.into(), title(key));
            }
        });
        self.state.values.insert("persona".into(), persona.into());
        r.response
    }

    fn names(&mut self, ui: &mut Ui) {
        ui.heading(self.say("Names", "Nomes"));
        let help = self.say(
            "Names that Luna writes wrong: artists, people, places. One per line.",
            "Nomes que a Luna escreve errado: artistas, pessoas, lugares. Um por linha.",
        );
        ui.label(RichText::new(help).size(12.5).weak());
        let edit = TextEdit::multiline(&mut self.state.names).desired_rows(5).desired_width(f32::INFINITY);
        ui.add_enabled(self.state.names_readable, edit);
    }

    pub fn settings_bottom(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        if let Some(message) = &self.message {
            match message {
                Ok(text) => ui.label(text),
                Err(text) => ui.colored_label(ui.visuals().error_fg_color, text),
            };
            ui.add_space(4.0);
        }
        ui.horizontal(|ui| {
            if ui.button(self.say("Restore the defaults", "Restaurar os padrões")).clicked() {
                self.state.restore();
                self.message = None;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let save = Button::new(RichText::new(self.say("Save", "Salvar")).strong()).min_size([90.0, 28.0].into());
                let keys = ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::S));
                let can = (self.state.changed() || self.state.broken) && self.state.valid();
                if ui.add_enabled(can, save).clicked() || can && keys {
                    self.save(ui.ctx());
                }
            });
        });
        ui.add_space(6.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// It only reads the names: no microphone is opened. The second time used to be able to crash.
    #[test]
    fn the_microphones_are_listed_more_than_once() {
        for _ in 0..5 {
            list_microphones(egui::Context::default()).recv().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}
