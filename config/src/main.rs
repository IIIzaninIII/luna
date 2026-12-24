//! luna_config — a window to change Luna's settings. It writes settings.json, which `luna_engine --mic` reads when it
//! opens, and names.txt.
//!
//!   luna_config [--lang en|pt]      (default: Portuguese if Windows is in Portuguese, else English)
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod state;
mod texts;

use std::sync::mpsc::{Receiver, channel};

use eframe::egui::{self, Align, Button, CentralPanel, Color32, ComboBox, DragValue, Layout, Panel, RichText, ScrollArea, TextEdit, Ui};
use luna_common::settings::{Kind, SETTINGS, is_list, number};
use serde_json::Value;

use state::State;
use texts::Language;

struct App {
    lang: Language,
    state: State,
    mics: Vec<String>,
    /// The list comes from another thread: the one of the window has COM in a mode that cpal does not take.
    listing: Option<Receiver<Vec<String>>>,
    /// What the last save did, or what was wrong with the files.
    message: Option<Result<String, String>>,
    closing: bool,
}

fn list_microphones(ctx: egui::Context) -> Receiver<Vec<String>> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let (send, list) = channel();
    std::thread::spawn(move || {
        let devices = cpal::default_host().input_devices().map(Iterator::collect::<Vec<_>>).unwrap_or_default();
        let _ = send.send(devices.iter().filter_map(|d| Some(d.description().ok()?.name().to_string())).collect());
        ctx.request_repaint();
    });
    list
}

/// ms, s, dB or nothing, from the name of the option.
fn unit(key: &str) -> &'static str {
    match key.rsplit('-').next() {
        Some("ms") => " ms",
        Some("s") => " s",
        Some("db") => " dB",
        _ => "",
    }
}

impl App {
    fn new(lang: Language, folder: std::path::PathBuf, ctx: &egui::Context) -> App {
        let (state, problems) = State::open(folder);
        let mut problem = problems.join("\n");
        if state.broken {
            problem += lang.pick("\nLuna does not open like this. Saving here replaces the file.",
                "\nA Luna não abre assim. Salvar aqui substitui o arquivo.");
        }
        let message = (!problem.is_empty()).then_some(Err(problem));
        App { lang, state, mics: Vec::new(), listing: Some(list_microphones(ctx.clone())), message, closing: false }
    }

    fn say(&self, english: &'static str, portuguese: &'static str) -> &'static str {
        self.lang.pick(english, portuguese)
    }

    fn save(&mut self) -> bool {
        let done = self.state.save();
        let ok = done.is_ok();
        let saved = self.say("Saved. Close Luna and open it again to use it.", "Salvo. Feche e abra a Luna de novo para valer.");
        self.message = Some(done.map(|_| saved.to_string()));
        ok
    }

    fn setting(&mut self, ui: &mut Ui, key: &'static str) {
        let kind = &SETTINGS.iter().find(|(k, _)| *k == key).unwrap().1;
        let [en, en_help, pt, pt_help] = texts::of(key).unwrap();
        let (label, help) = (self.say(en, pt), self.say(en_help, pt_help));
        let needed = match key {
            "stt-model" => self.state.flag("text"),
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
            Kind::Text(_) | Kind::List(_) => {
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
            let there = self.state.models.iter().any(|m| m == name) || std::path::Path::new(name).is_dir();
            if there { name.to_string() } else { format!("{name} ({missing})") }
        };
        let mut names = vec!["cohere-2b-int8".to_string(), "cohere-nano-int8".into()];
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

    fn bottom(&mut self, ui: &mut Ui) {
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
                    self.save();
                }
            });
        });
        ui.add_space(6.0);
    }

    /// Asks before what was changed is lost.
    fn close(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.viewport().close_requested()) && self.state.changed() && !self.closing {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.closing = true;
        }
        if !self.closing {
            return;
        }
        let mut leave = false;
        egui::Modal::new(egui::Id::unique("close")).show(ctx, |ui| {
            ui.label(self.say("Save the changes before closing?", "Salvar as mudanças antes de fechar?"));
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(self.state.valid(), Button::new(self.say("Save", "Salvar"))).clicked() {
                    leave = self.save();
                    self.closing = leave;
                }
                leave |= ui.button(self.say("Do not save", "Não salvar")).clicked();
                if ui.button(self.say("Cancel", "Cancelar")).clicked() {
                    self.closing = false;
                }
            });
        });
        if leave {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        self.window(ui);
    }

    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        Color32::to_normalized_gamma_f32(visuals.panel_fill)
    }
}

impl App {
    fn window(&mut self, ui: &mut Ui) {
        if let Some(mics) = self.listing.as_ref().and_then(|l| l.try_recv().ok()) {
            (self.mics, self.listing) = (mics, None);
        }
        Panel::bottom("bottom").show(ui, |ui| self.bottom(ui));
        CentralPanel::default().show(ui, |ui| {
            ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                // room for the scroll bar
                egui::Frame::NONE.inner_margin(egui::Margin { right: 14, ..Default::default() }).show(ui, |ui| {
                    for (en, pt, keys) in texts::MAIN {
                        ui.heading(self.say(en, pt));
                        ui.add_space(4.0);
                        keys.iter().for_each(|key| self.setting(ui, key));
                        ui.separator();
                    }
                    self.names(ui);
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
                });
            });
        });
        let ctx = ui.ctx().clone();
        self.close(&ctx);
    }
}

/// A crescent, for the icon of the window.
fn moon() -> egui::IconData {
    const SIDE: i32 = 64;
    let inside = |x: i32, y: i32, cx: i32, cy: i32, r: i32| (x - cx).pow(2) + (y - cy).pow(2) < r * r;
    let lit = |i: i32| inside(i % SIDE, i / SIDE, 32, 32, 29) && !inside(i % SIDE, i / SIDE, 44, 24, 24);
    let rgba = (0..SIDE * SIDE).flat_map(|i| if lit(i) { [245, 205, 95, 255] } else { [0; 4] }).collect();
    egui::IconData { rgba, width: SIDE as u32, height: SIDE as u32 }
}

/// There is no console to write to.
fn show_error(text: &str) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MessageBoxW};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    unsafe { MessageBoxW(std::ptr::null_mut(), wide(text).as_ptr(), wide("Luna").as_ptr(), MB_ICONERROR) };
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let lang = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => Language::of_windows(),
        ["--lang", "en"] => Language::English,
        ["--lang", "pt"] => Language::Portuguese,
        _ => return show_error("usage: luna_config [--lang en|pt]"),
    };
    let title = lang.pick("Luna settings", "Configurações da Luna");
    let viewport = egui::ViewportBuilder::default().with_inner_size([620.0, 760.0]).with_min_inner_size([540.0, 360.0]);
    let options = eframe::NativeOptions { viewport: viewport.with_icon(moon()), centered: true, ..Default::default() };
    let run = eframe::run_native(title, options, Box::new(move |cc| {
        cc.egui_ctx.all_styles_mut(|s| {
            s.text_styles.values_mut().for_each(|f| f.size *= 1.1);
            // the text of egui is a grey that is hard to read
            let strong = s.visuals.strong_text_color();
            s.visuals.widgets.noninteractive.fg_stroke.color = strong.gamma_multiply(0.9);
            s.visuals.weak_text_alpha = 0.75;
        });
        Ok(Box::new(App::new(lang, luna_common::files::home(), &cc.egui_ctx)))
    }));
    if let Err(e) = run {
        show_error(&e.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, Shape};

    /// The window with no window: what it draws is only looked at.
    struct Screen {
        ctx: egui::Context,
        app: App,
        shapes: Vec<egui::epaint::ClippedShape>,
        time: f64,
    }

    impl Screen {
        fn frame(&mut self, events: Vec<Event>) {
            self.time += 0.1;
            let rect = Some(Rect::from_min_size(Pos2::ZERO, [620.0, 2400.0].into()));
            let input = egui::RawInput { screen_rect: rect, time: Some(self.time), events, focused: true, ..Default::default() };
            let app = &mut self.app;
            let mut output = self.ctx.run_ui(input, |ui| app.window(ui));
            output.textures_delta.clear();
            self.shapes = output.shapes;
        }

        /// Where the first of these texts is.
        fn find(&self, text: &str) -> Option<Pos2> {
            self.shapes.iter().find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text() == text => Some(t.pos + t.galley.size() / 2.0),
                _ => None,
            })
        }

        fn click(&mut self, text: &str) {
            let pos = self.find(text).unwrap_or_else(|| panic!("no {text}"));
            self.click_at(pos);
        }

        fn click_at(&mut self, pos: Pos2) {
            self.frame(vec![Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                self.frame(vec![Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }]);
            }
            self.frame(vec![]);
        }

        fn enter(&mut self, text: &str) {
            self.frame(vec![Event::Text(text.into())]);
            let key = |pressed| Event::Key { key: Key::Enter, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE };
            self.frame(vec![key(true)]);
            self.frame(vec![key(false)]);
        }
    }

    #[test]
    fn typing_choosing_and_saving() {
        let folder = std::env::temp_dir().join(format!("luna_config_window_{}", std::process::id()));
        std::fs::create_dir_all(folder.join("models/cohere-nano-int8")).unwrap();
        let ctx = egui::Context::default();
        let app = App::new(Language::Portuguese, folder.clone(), &ctx);
        let mut s = Screen { ctx, app, shapes: vec![], time: 0.0 };
        (0..3).for_each(|_| s.frame(vec![]));

        s.click("0,45");
        s.enter("0,5");
        assert_eq!(s.app.state.values["threshold"], 0.5);
        s.click("cohere-2b-int8 (não instalado)");
        s.click("cohere-nano-int8");
        s.click("4");
        s.enter("99"); // more than the window takes
        let names = s.find("Nomes").unwrap() + egui::vec2(0.0, 70.0);
        s.click_at(names);
        s.frame(vec![Event::Text("Djavan".into())]);
        s.click("Avançado");
        (0..10).for_each(|_| s.frame(vec![]));
        s.click("500");
        s.frame(vec![Event::Text("x".into())]);
        assert!(!s.app.state.valid());
        s.click("padrão"); // the first one: of the model
        assert_eq!(s.app.state.text("stt-model"), "cohere-2b-int8");
        s.app.state.values.insert("reask-ms".into(), "none".into());
        s.frame(vec![]);
        s.click("Salvar");
        assert!(matches!(s.app.message, Some(Ok(_))) && !s.app.state.changed());

        let saved = luna_common::settings::read(&folder.join("settings.json")).unwrap().unwrap();
        assert_eq!(Value::from(saved), serde_json::json!({"threshold": 0.5, "wait-s": 30, "reask-ms": "none"}));
        assert_eq!(std::fs::read_to_string(folder.join("names.txt")).unwrap(), "Djavan\n");
        std::fs::remove_dir_all(folder).unwrap();
    }
}
