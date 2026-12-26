//! Luna — the window of the assistant. It downloads the speech model, starts and stops `luna_brain` (which opens
//! `luna_engine`), shows what was said and answered, and changes the settings (settings.json, which `luna_engine --mic`
//! reads when it opens, and names.txt).
//!
//!   Luna [--lang en|pt]      (default: Portuguese if Windows is in Portuguese, else English)
#![allow(non_snake_case)] // the name of the program
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;
mod luna_tab;
mod models;
mod settings_tab;
mod spotify;
mod state;
mod texts;
mod win;

use std::path::PathBuf;
use std::sync::mpsc::Receiver;

use eframe::egui::{self, Button, CentralPanel, Color32, Panel, ScrollArea, Ui};

use engine::Engine;
use models::{Download, Failure, MODELS, installed};
use spotify::Spotify;
use state::State;
use texts::Language;

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Luna,
    Settings,
}

struct App {
    lang: Language,
    /// Where the files of the user are, and models/.
    home: PathBuf,
    tab: Tab,
    state: State,
    mics: Vec<String>,
    listing: Option<Receiver<Vec<String>>>,
    /// What the last save did, or what was wrong with the files.
    message: Option<Result<String, String>>,
    engine: Engine,
    /// The models marked to download, in the order of MODELS.
    marked: [bool; MODELS.len()],
    /// The list of models was asked for, with one already here.
    more_models: bool,
    download: Option<Download>,
    failure: Option<Failure>,
    has_visual_cpp: bool,
    spotify: Spotify,
    closing: bool,
}

impl App {
    fn new(lang: Language, home: PathBuf, ctx: &egui::Context) -> App {
        let (state, problems) = State::open(home.clone());
        let mut problem = problems.join("\n");
        if state.broken {
            problem += lang.pick("\nLuna does not open like this. Saving here replaces the file.",
                "\nA Luna não abre assim. Salvar aqui substitui o arquivo.");
        }
        let model = state.text("stt-model");
        App {
            lang,
            tab: if problem.is_empty() { Tab::Luna } else { Tab::Settings },
            marked: MODELS.each_ref().map(|m| m.name == model),
            more_models: false,
            home,
            state,
            mics: Vec::new(),
            listing: Some(settings_tab::list_microphones(ctx.clone())),
            message: (!problem.is_empty()).then_some(Err(problem)),
            engine: Engine::default(),
            download: None,
            failure: None,
            has_visual_cpp: win::has_visual_cpp(),
            spotify: Spotify::new(if cfg!(test) { "Luna/test window" } else { luna_common::vault::SPOTIFY }),
            closing: false,
        }
    }

    fn say(&self, english: &'static str, portuguese: &'static str) -> &'static str {
        self.lang.pick(english, portuguese)
    }

    /// Whether the text was asked for and its model is not here.
    fn model_missing(&self) -> bool {
        self.state.saved_flag("text") && !installed(&self.home, self.state.saved_text("stt-model"))
    }

    fn start(&mut self, ctx: &egui::Context) {
        // with no text there is nothing to understand. It is said here too, because with no settings.json the engine would
        // only show the detections
        let (file, what) = if self.state.saved_flag("text") { ("luna_brain.exe", "--text") } else { ("luna_engine.exe", "--command") };
        let program = std::env::current_exe().unwrap_or_default().with_file_name(file);
        let ctx = ctx.clone();
        self.engine.start(&program, &self.home, &["--mic", what], move || ctx.request_repaint());
    }

    fn save(&mut self, ctx: &egui::Context) -> bool {
        let done = self.state.save();
        let ok = done.is_ok();
        let mut saved = self.say("Saved.", "Salvo.");
        if ok && self.engine.on() {
            self.engine.stop();
            if !self.model_missing() {
                self.start(ctx);
                saved = self.say("Saved. Luna opened again with the new settings.", "Salvo. A Luna reabriu com as novas configurações.");
            }
        }
        if ok && self.model_missing() {
            let model = self.state.saved_text("stt-model");
            self.marked = MODELS.each_ref().map(|m| m.name == model);
            self.tab = Tab::Luna;
        }
        self.message = Some(done.map(|_| saved.to_string()));
        ok
    }

    /// What came from the other threads since the last frame.
    fn update(&mut self) {
        self.engine.update();
        self.spotify.update();
        if let Some(mics) = self.listing.as_ref().and_then(|l| l.try_recv().ok()) {
            (self.mics, self.listing) = (mics, None);
        }
        if let Some(end) = self.download.as_ref().and_then(Download::ended) {
            let models = self.download.take().unwrap().models;
            match end {
                Ok(()) => {
                    self.more_models = false;
                    // the one in the settings goes on being used; without it, the first one, which gets more right
                    if self.model_missing() {
                        self.use_model(models[0].name);
                    }
                }
                Err(e) => self.failure = Some(e).filter(|e| *e != Failure::Canceled),
            }
        }
    }

    fn use_model(&mut self, name: &str) {
        self.failure = self.state.save_one("stt-model", name.into()).err().map(Failure::Other);
    }

    fn window(&mut self, ui: &mut Ui) {
        self.update();
        let ctx = ui.ctx().clone();
        Panel::top("tabs").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Luna, "Luna");
                ui.selectable_value(&mut self.tab, Tab::Settings, self.lang.pick("Settings", "Configurações"));
            });
            ui.add_space(4.0);
        });
        if self.tab == Tab::Settings {
            Panel::bottom("bottom").show(ui, |ui| self.settings_bottom(ui));
        }
        CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Luna => self.luna(ui),
            Tab::Settings => {
                ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    // room for the scroll bar
                    let room = egui::Margin { right: 14, ..Default::default() };
                    egui::Frame::NONE.inner_margin(room).show(ui, |ui| self.settings(ui));
                });
            }
        });
        self.close(&ctx);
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
                    leave = self.save(ctx);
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

/// A crescent, for the icon of the window.
fn moon() -> egui::IconData {
    const SIDE: i32 = 64;
    let inside = |x: i32, y: i32, cx: i32, cy: i32, r: i32| (x - cx).pow(2) + (y - cy).pow(2) < r * r;
    let lit = |i: i32| inside(i % SIDE, i / SIDE, 32, 32, 29) && !inside(i % SIDE, i / SIDE, 44, 24, 24);
    let rgba = (0..SIDE * SIDE).flat_map(|i| if lit(i) { [245, 205, 95, 255] } else { [0; 4] }).collect();
    egui::IconData { rgba, width: SIDE as u32, height: SIDE as u32 }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let lang = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => Language::of_windows(),
        ["--lang", "en"] => Language::English,
        ["--lang", "pt"] => Language::Portuguese,
        _ => return win::show_error("usage: Luna [--lang en|pt]"),
    };
    let viewport = egui::ViewportBuilder::default().with_inner_size([620.0, 760.0]).with_min_inner_size([540.0, 360.0]);
    let options = eframe::NativeOptions { viewport: viewport.with_icon(moon()), centered: true, ..Default::default() };
    let run = eframe::run_native("Luna", options, Box::new(move |cc| {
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
        win::show_error(&e.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Status;
    use serde_json::Value;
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
    fn connecting_spotify() {
        use luna_common::vault::{self, Access, SCOPES};
        const NAME: &str = "Luna/test window";
        let folder = std::env::temp_dir().join(format!("luna_spotify_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        vault::forget(NAME);
        for lang in [Language::English, Language::Portuguese] {
            let ctx = egui::Context::default();
            let mut s = Screen { app: App::new(lang, folder.clone(), &ctx), ctx, shapes: vec![], time: 0.0 };
            s.app.tab = Tab::Settings;
            (0..3).for_each(|_| s.frame(vec![]));
            let fits = |s: &Screen| {
                for shape in &s.shapes {
                    if let Shape::Text(t) = &shape.shape {
                        assert!(t.pos.x + t.galley.size().x < 610.0, "{}", t.galley.text());
                    }
                }
            };
            fits(&s);
            let connect = lang.pick("Connect", "Conectar");
            s.click(connect); // with nothing written, nothing happens
            assert!(s.app.spotify.failed().is_none());
            let field = s.find(lang.pick("3. Paste its Client ID here:", "3. Cole aqui o Client ID dele:")).unwrap();
            s.click_at(field + egui::vec2(250.0, 0.0));
            s.frame(vec![Event::Text("0123456789abcdef0123456789abcdef".into())]);
            s.frame(vec![]);
            // there is no luna_brain here
            s.click(connect);
            assert_eq!(s.app.spotify.failed(), Some("fell"));
            assert!(s.find(lang.pick("The login did not work. Try again.", "O login não funcionou. Tente de novo.")).is_some());
            // from before Luna could do more than playing
            let since = vault::now() - 86_400 * 100 - 60;
            let mut access = Access { client: "c".into(), refresh: "r".into(), since, scopes: String::new() };
            vault::write(NAME, &access).unwrap();
            s.app.spotify = Spotify::new(NAME);
            s.frame(vec![]);
            let text = lang.pick("Connected. You will have to log in again in 79 day(s).", "Conectado. Você vai precisar entrar de novo daqui a 79 dia(s).");
            let more = lang.pick(
                "To like songs and to use your playlists, log in again once.",
                "Para curtir músicas e usar as suas playlists, entre de novo uma vez.",
            );
            assert!(s.find(text).is_some() && s.find(more).is_some());
            fits(&s);
            access.scopes = SCOPES.into();
            vault::write(NAME, &access).unwrap();
            s.app.spotify = Spotify::new(NAME);
            s.frame(vec![]);
            assert!(s.find(text).is_some() && s.find(more).is_none());
            s.click(lang.pick("Disconnect", "Desconectar"));
            assert!(vault::read(NAME).is_none() && s.find(connect).is_some());
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn typing_choosing_and_saving() {
        let folder = std::env::temp_dir().join(format!("luna_settings_{}", std::process::id()));
        std::fs::create_dir_all(folder.join("models/cohere-nano-int8")).unwrap();
        let ctx = egui::Context::default();
        let app = App::new(Language::Portuguese, folder.clone(), &ctx);
        let mut s = Screen { ctx, app, shapes: vec![], time: 0.0 };
        (0..3).for_each(|_| s.frame(vec![]));

        s.click("Configurações");
        s.click("0,45");
        s.enter("0,5");
        assert_eq!(s.app.state.values["threshold"], 0.5);
        s.click("cohere-2b-int8 (não instalado)");
        s.click("cohere-nano-int8 (não instalado)");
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

    /// Nothing here opens the engine, which would listen to the microphone.
    #[test]
    fn the_model_first_and_then_what_was_said() {
        let folder = std::env::temp_dir().join(format!("luna_window_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let ctx = egui::Context::default();
        let app = App::new(Language::Portuguese, folder.clone(), &ctx);
        let mut s = Screen { ctx, app, shapes: vec![], time: 0.0 };
        (0..3).for_each(|_| s.frame(vec![]));
        assert!(s.find("Completo (3,1 GB)").is_some() && s.find("Baixar (3,1 GB)").is_some() && s.find("Iniciar").is_none());
        assert_eq!(s.app.marked, [true, false]);
        s.click("Leve (0,7 GB)");
        assert!(s.app.marked == [true, true] && s.find("Baixar (3,8 GB)").is_some());
        s.click("Completo (3,1 GB)");
        assert_eq!(s.app.marked, [false, true]);

        // with the text off there is nothing to download
        s.app.state.save_one("text", false.into()).unwrap();
        s.frame(vec![]);
        assert!(s.find("Iniciar").is_some() && s.find("Parada").is_some());
        s.app.engine.heard.err("2026-12-24 11:44:34 microphone unavailable: x; retrying in 5 s");
        s.frame(vec![]);
        assert!(s.app.engine.heard.status == Status::NoMicrophone && s.find("Sem microfone").is_some());
        s.app.engine.heard.out(r#"{"transcript": true, "final": true, "part": 1, "text": "Toca Djavan."}"#);
        s.app.engine.heard.out(r#"{"command": true, "part": 1, "dur_s": 2.5, "reason": "turn"}"#);
        s.app.engine.heard.out(r#"{"answer": true, "text": "Volume em 30%."}"#);
        s.frame(vec![]);
        let shown = ["Toca Djavan.", "Comando de 2,5 s", "Volume em 30%."].map(|text| s.find(text).unwrap().y);
        assert!(shown.is_sorted());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
