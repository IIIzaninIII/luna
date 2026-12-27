//! Luna — the window of the assistant. It downloads the models and llama.cpp, starts and stops `luna_brain` (which opens
//! `luna_engine`), shows what was said and answered, and changes the memory and the settings (settings.json, which `luna_engine --mic`
//! and `luna_brain` read when they open, and names.txt).
//!
//!   Luna [--lang en|pt]      (default: Portuguese if Windows is in Portuguese, else English)
#![allow(non_snake_case)] // the name of the program
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;
mod luna_tab;
mod memory_tab;
mod models;
mod settings_tab;
mod spotify;
mod state;
mod texts;
mod win;

use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;

use eframe::egui::{self, Button, CentralPanel, Color32, Panel, ScrollArea, Ui};

use engine::Engine;
use luna_common::llms::{self, LLMS, Wrong, llama};
use luna_common::settings::AUTO;
use memory_tab::MemoryTab;
use models::{Download, Failure, MODELS, What, installed, suggested};
use spotify::Spotify;
use state::State;
use texts::Language;

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Luna,
    Memory,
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
    /// The same, in the order of LLMS, and those whose license was accepted.
    marked_llms: [bool; LLMS.len()],
    accepted: [bool; LLMS.len()],
    /// A model of the user, being chosen, and what was wrong with it.
    picking: Option<Receiver<Option<PathBuf>>>,
    wrong: Option<Wrong>,
    /// None until it is known.
    machine: Option<win::Machine>,
    looking: Option<Receiver<win::Machine>>,
    /// The list of models was asked for, with one already here.
    more_models: bool,
    download: Option<Download>,
    failure: Option<Failure>,
    has_visual_cpp: bool,
    spotify: Spotify,
    memory: MemoryTab,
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
            marked_llms: [false; LLMS.len()],
            accepted: [false; LLMS.len()],
            picking: None,
            wrong: None,
            machine: None,
            looking: (!cfg!(test)).then(|| look_at_machine(ctx.clone())),
            more_models: false,
            memory: MemoryTab::new(&home),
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

    /// Whether there is no language model to answer.
    fn brain_missing(&self) -> bool {
        self.state.saved_flag("text") && (llama(&self.home).is_none() || !self.any_llm())
    }

    fn any_llm(&self) -> bool {
        // one of the user only opens if it is the chosen one
        LLMS.iter().any(|m| m.installed(&self.home)) || self.own_llms().iter().any(|f| *f == self.state.saved_text("llm") && Path::new(f).is_file())
    }

    /// The files that the user added.
    fn own_llms(&self) -> Vec<String> {
        self.state.saved_text("llm-files").split('|').filter(|f| !f.is_empty()).map(String::from).collect()
    }

    /// Opens Luna again with this model.
    fn use_llm(&mut self, ctx: &egui::Context, name: &str) {
        self.failure = self.state.save_one("llm", name.into()).err().map(Failure::Other);
        self.reopen(ctx);
    }

    fn add_llm(&mut self, ctx: &egui::Context, file: &Path) {
        let file = match llms::check(file) {
            Ok(file) => file.to_string_lossy().into_owned(),
            Err(wrong) => return self.wrong = Some(wrong),
        };
        let mut all = self.own_llms();
        if !all.contains(&file) {
            all.push(file.clone());
        }
        match self.state.save_one("llm-files", all.join("|").into()) {
            Ok(()) => self.use_llm(ctx, &file),
            Err(e) => self.failure = Some(Failure::Other(e)),
        }
    }

    /// Only from the list: the file stays where it is.
    fn forget_llm(&mut self, ctx: &egui::Context, file: &str) {
        let all: Vec<String> = self.own_llms().into_iter().filter(|f| f != file).collect();
        self.failure = self.state.save_one("llm-files", all.join("|").into()).err().map(Failure::Other);
        if self.state.saved_text("llm") == file {
            self.use_llm(ctx, AUTO);
        }
    }

    /// The one for this computer comes marked, and who has only the ear is asked.
    fn know(&mut self, machine: win::Machine) {
        self.machine = Some(machine);
        if let Some(model) = suggested(&machine).filter(|_| self.brain_missing()) {
            let none = !self.any_llm();
            self.marked_llms = LLMS.each_ref().map(|m| none && m.name == model.name);
            self.more_models |= !self.engine.on();
        }
    }

    /// With the new settings, or with what was downloaded. False if it was not open.
    fn reopen(&mut self, ctx: &egui::Context) -> bool {
        let on = self.engine.on();
        if on {
            self.engine.stop();
            if !self.model_missing() {
                self.start(ctx);
            }
        }
        on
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
        if ok && self.reopen(ctx) && !self.model_missing() {
            saved = self.say("Saved. Luna opened again with the new settings.", "Salvo. A Luna reabriu com as novas configurações.");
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
    fn update(&mut self, ctx: &egui::Context) {
        self.engine.update();
        self.spotify.update();
        if let Some(mics) = self.listing.as_ref().and_then(|l| l.try_recv().ok()) {
            (self.mics, self.listing) = (mics, None);
        }
        if let Some(machine) = self.looking.as_ref().and_then(|l| l.try_recv().ok()) {
            self.looking = None;
            self.know(machine);
        }
        if let Some(file) = self.picking.as_ref().and_then(|p| p.try_recv().ok()) {
            self.picking = None;
            if let Some(file) = file {
                self.add_llm(ctx, &file);
            }
        }
        if let Some(end) = self.download.as_ref().and_then(Download::ended) {
            let items = self.download.take().unwrap().items;
            match end {
                Ok(()) => {
                    self.more_models = false;
                    // the one in the settings goes on being used; without it, the first one, which gets more right
                    let speech = items.iter().find_map(|i| if let What::Speech(name) = i.what { Some(name) } else { None });
                    if let Some(name) = speech.filter(|_| self.model_missing()) {
                        self.use_model(name);
                    }
                    // what is open does not look for a new model
                    if items.iter().any(|i| i.what != What::Speech(speech.unwrap_or_default())) {
                        self.reopen(ctx);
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
        let ctx = ui.ctx().clone();
        self.update(&ctx);
        Panel::top("tabs").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Luna, "Luna");
                ui.selectable_value(&mut self.tab, Tab::Memory, self.lang.pick("Memory", "Memória"));
                ui.selectable_value(&mut self.tab, Tab::Settings, self.lang.pick("Settings", "Configurações"));
            });
            ui.add_space(4.0);
        });
        if self.tab == Tab::Settings {
            Panel::bottom("bottom").show(ui, |ui| self.settings_bottom(ui));
        }
        CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Luna => self.luna(ui),
            tab => {
                ScrollArea::vertical().id_salt(tab as u8).auto_shrink(false).show(ui, |ui| {
                    // room for the scroll bar
                    let room = egui::Margin { right: 14, ..Default::default() };
                    egui::Frame::NONE.inner_margin(room).show(ui, |ui| if tab == Tab::Memory { self.memory(ui) } else { self.settings(ui) });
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

fn look_at_machine(ctx: egui::Context) -> Receiver<win::Machine> {
    let (send, machine) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = send.send(win::machine());
        ctx.request_repaint();
    });
    machine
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

        /// In a menu, which is drawn over the rest.
        fn choose(&mut self, text: &str) {
            let all = self.shapes.iter().rev().find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text() == text => Some(t.pos + t.galley.size() / 2.0),
                _ => None,
            });
            self.click_at(all.unwrap_or_else(|| panic!("no {text}")));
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

    /// All of it invented, and with no brain open.
    #[test]
    fn what_luna_knows() {
        use luna_common::memory::{Fact, Store};
        for lang in [Language::Portuguese, Language::English] {
            let say = |en, pt| lang.pick(en, pt);
            let folder = std::env::temp_dir().join(format!("luna_tab_{}", std::process::id()));
            std::fs::create_dir_all(&folder).unwrap();
            let mut brain = Store::open(Some(folder.join("memory")));
            let fact = |subject, mark, text: &str| {
                Fact { subject, mark, day: "2026-12-26".into(), text: text.into(), until: String::new(), before: None }
            };
            let long = "Gosto de passear no parque da cidade inventada aos domingos de manhã, quando não chove, com uma garrafa de \
                        água, um livro e o cachorro da vizinha";
            brain.change(|f| f.extend([
                fact(0, None, "Trabalho na Padaria Lagoa"),
                fact(0, Some(3), "Tenho alergia a amendoim"),
                fact(1, Some(6), "Minha irmã se chama Clara Inventada"),
                fact(2, None, long),
            ])).unwrap();
            let ctx = egui::Context::default();
            let mut s = Screen { app: App::new(lang, folder.clone(), &ctx), ctx, shapes: vec![], time: 0.0 };
            s.frame(vec![]);
            s.click(say("Memory", "Memória"));
            let fits = |s: &Screen| {
                for shape in &s.shapes {
                    if let Shape::Text(t) = &shape.shape {
                        assert!(t.pos.x + t.galley.size().x < 610.0, "{}", t.galley.text());
                    }
                }
            };
            fits(&s);
            let looked = |s: &mut Screen| {
                std::thread::sleep(std::time::Duration::from_millis(1100));
                s.frame(vec![]);
                s.frame(vec![]);
            };
            let texts = |s: &Screen| s.app.memory_facts();
            let about = [say("2026-12-26", "26/12/2026"), say("sensitive: Health", "sensível: Saúde")].join(" · ");
            assert!(s.find(&about).is_some() && s.find(long).is_some());

            // corrected, and back
            let write = |s: &mut Screen, old: &str, new: &str| {
                let place = s.find(old).unwrap();
                s.click_at(place);
                let all = Event::Key { key: Key::A, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::COMMAND };
                s.frame(vec![all]);
                s.frame(vec![Event::Text(new.into())]);
                s.frame(vec![]);
                s.click(say("Save correction", "Salvar correção"));
            };
            let correct = say("Correct", "Corrigir");
            s.click(correct);
            write(&mut s, "Trabalho na Padaria Lagoa", "Minha senha é girassol");
            assert!(texts(&s).contains(&"Trabalho na Padaria Lagoa".into()), "{:?}", texts(&s));
            fits(&s);
            write(&mut s, "Minha senha é girassol", "Trabalho no Mercado Rio Claro.");
            assert!(brain.refresh().unwrap() && brain.facts().iter().any(|f| f.text == "Trabalho no Mercado Rio Claro"));
            assert!(s.find(say("before: \"Trabalho na Padaria Lagoa\"", "antes: \"Trabalho na Padaria Lagoa\"")).is_some());
            s.click(say("Go back", "Voltar"));
            assert!(texts(&s).contains(&"Trabalho na Padaria Lagoa".into()));
            // deleted, and back
            let delete = say("Delete", "Apagar");
            s.click(delete);
            assert_eq!(texts(&s).len(), 3);
            fits(&s);
            s.click(say("Undo", "Desfazer"));
            assert_eq!(texts(&s).len(), 4);
            // Luna keeps something while the window is open
            brain.change(|f| f.push(fact(2, None, "Gosto de samba"))).unwrap();
            looked(&mut s);
            assert!(s.find("Gosto de samba").is_some());

            // what she kept alone, in the other tab
            brain.refresh().unwrap();
            let home = fact(0, None, "Moro em Vila Imaginária");
            let trip = Fact { until: "2027-01-10".into(), before: Some(Box::new(home)), ..fact(0, None, "Estou em Rio Claro") };
            brain.change(|f| f.push(trip)).unwrap();
            looked(&mut s);
            let about = [say("2026-12-26", "26/12/2026"), say("until 2027-01-10", "vale até 10/01/2027")].join(" · ");
            assert!(s.find(&about).is_some());
            s.app.engine.heard.out(r#"{"kept": true, "corrected": true, "text": "Estou em Rio Claro"}"#);
            // with the text off there is nothing to download
            s.app.state.save_one("text", false.into()).unwrap();
            s.click("Luna");
            assert!(s.find(say("Corrected in the memory: \"Estou em Rio Claro\"", "Corrigi na memória: \"Estou em Rio Claro\"")).is_some());
            s.click(say("Undo", "Desfazer"));
            assert!(texts(&s).contains(&"Moro em Vila Imaginária".into()) && !texts(&s).contains(&"Estou em Rio Claro".into()));
            assert!(s.find(say("Undo", "Desfazer")).is_none());
            brain.refresh().unwrap();
            brain.change(|f| f.retain(|f| f.text != "Moro em Vila Imaginária")).unwrap();
            s.click(say("Memory", "Memória"));
            looked(&mut s);

            // what is there when its kind becomes "never"
            let saved = || luna_common::settings::read(&folder.join("settings.json")).unwrap().unwrap_or_default();
            let row = |s: &Screen, text: &str| Pos2::new(450.0, s.find(text).unwrap().y);
            let place = row(&s, say("Health", "Saúde"));
            s.click_at(place);
            s.choose(say("Never", "Nunca"));
            assert_eq!(saved()["memory-health"], "never");
            assert!(s.find("• Tenho alergia a amendoim").is_some());
            s.click(say("Leave them", "Deixar"));
            assert_eq!(texts(&s).len(), 5);
            let place = row(&s, say("Other people", "Outras pessoas"));
            s.click_at(place);
            s.choose(say("Never", "Nunca"));
            s.click(say("Delete them", "Apagar estes"));
            assert!(texts(&s).len() == 4 && !texts(&s).iter().any(|t| t.contains("Clara")));
            // what is kept as common text is asked about
            for (answer, then) in [(say("Cancel", "Cancelar"), None), (say("Allow", "Liberar"), Some("keep"))] {
                let place = row(&s, say("Passwords and codes", "Senhas e códigos"));
                s.click_at(place);
                s.choose(say("Keep", "Guardar"));
                s.click(answer);
                assert_eq!(saved().get("memory-password").and_then(Value::as_str), then);
            }
            // a word
            let place = s.find(say("a word or a name", "uma palavra ou um nome")).unwrap();
            s.click_at(place);
            s.frame(vec![Event::Text("Samba".into())]);
            s.frame(vec![]);
            s.click(say("Block", "Bloquear"));
            assert!(saved()["memory-blocked"] == "Samba" && s.find("• Gosto de samba").is_some());
            s.click(say("Delete them", "Apagar estes"));
            assert_eq!(texts(&s).len(), 3);
            s.click("Samba  ×");
            assert!(saved().get("memory-blocked").is_none());

            s.click(say("Use the memory", "Usar a memória"));
            assert_eq!(saved()["memory"], false);
            assert!(!s.app.state.changed());
            s.click(say("Delete everything...", "Apagar tudo..."));
            s.click(say("Cancel", "Cancelar"));
            assert_eq!(texts(&s).len(), 3);
            s.click(say("Delete everything...", "Apagar tudo..."));
            s.click(say("Delete everything", "Apagar tudo"));
            assert!(texts(&s).is_empty() && s.find(say("Nothing yet.", "Nada ainda.")).is_some());
            assert!(brain.refresh().unwrap() && brain.facts().is_empty());
            std::fs::remove_dir_all(folder).unwrap();
        }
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
        s.click("Calorosa e direta");
        s.click("Só o essencial");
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
        assert_eq!(Value::from(saved), serde_json::json!({"persona": "brief", "threshold": 0.5, "wait-s": 30, "reask-ms": "none"}));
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

        // the language model for this computer comes marked, with llama.cpp
        s.app.know(win::Machine { gpu: 11.99, driver: 621, memory: 31.2 });
        s.frame(vec![]);
        assert!(s.find("Qwen4 35B (30,9 GB)").is_some() && s.find("Baixar (32,2 GB)").is_some());
        assert!(s.find("99% de acerto, 0,6 s para decidir. 9,8 GB da placa, 8,0 GB de memória.").is_some());
        s.click("Qwen4 35B (30,9 GB)");
        s.click("Gemma 4 12B (7,0 GB)");
        assert!(s.find("Baixar (8,3 GB)").is_some());
        s.click("Gemma 4 12B (7,0 GB)");
        // one of the user is used at once, from where it is, and llama.cpp is still missing
        let own = folder.join("Meu 7B.gguf");
        std::fs::write(&own, "<html>").unwrap();
        let ctx = s.ctx.clone();
        s.app.add_llm(&ctx, &own);
        assert!(s.app.wrong == Some(Wrong::NotGguf) && s.app.own_llms().is_empty());
        s.app.wrong = None;
        std::fs::write(&own, "GGUF").unwrap();
        (0..2).for_each(|_| s.app.add_llm(&ctx, &own));
        s.frame(vec![]);
        assert!(s.app.own_llms().len() == 1 && s.app.state.saved_text("llm") == own.to_str().unwrap());
        assert!(s.find("Meu 7B (em uso)").is_some() && s.app.brain_missing() && s.app.any_llm() && s.app.wanted().len() == 2);
        s.click("Tirar da lista");
        assert!(own.is_file() && s.app.own_llms().is_empty() && s.app.state.saved_text("llm") == AUTO);
        s.click("Experimentais");
        (0..10).for_each(|_| s.frame(vec![]));
        // one with a license of its own waits for it to be accepted
        s.click("LFM2.5 24B (13,6 GB)");
        s.click("Baixar (14,9 GB)");
        assert!(s.app.download.is_none() && s.app.wanted().len() == 3);
        for shape in &s.shapes {
            if let Shape::Text(t) = &shape.shape {
                assert!(t.pos.x + t.galley.size().x < 615.0, "{}", t.galley.text());
            }
        }
        s.app.marked_llms = [false; LLMS.len()];
        s.app.know(win::Machine { gpu: 0.0, driver: 0, memory: 15.8 });
        s.frame(vec![]);
        assert!(s.find("Baixar (0,7 GB)").is_some() && s.app.marked_llms.iter().all(|m| !m));

        // with the text off there is nothing to download
        s.app.more_models = false;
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
