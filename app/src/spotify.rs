//! The user's Spotify, in the settings: the Client ID of the app that the user created, and the login, which luna_brain does
//! in the browser. What comes out of it is in the Credential Manager of Windows, and not in settings.json.

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};

use eframe::egui::{self, Button, RichText, TextEdit, Ui};
use luna_common::vault::{self, Access};
use serde_json::Value;

use crate::App;
use crate::texts::Language;
use crate::win;

const PANEL: &str = "https://developer.spotify.com/dashboard";
/// What the user writes in the app: with the port that luna_brain uses.
const ADDRESS: &str = "http://127.0.0.1:8817/callback";

struct Login {
    child: Child,
    end: Receiver<String>,
}

impl Drop for Login {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Spotify {
    /// Where it is in the Credential Manager.
    name: String,
    access: Option<Access>,
    client: String,
    login: Option<Login>,
    /// The word that luna_brain ended with.
    failed: Option<String>,
}

impl Spotify {
    pub fn new(name: &str) -> Spotify {
        let access = vault::read(name);
        let client = access.as_ref().map(|a| a.client.clone()).unwrap_or_default();
        Spotify { name: name.into(), access, client, login: None, failed: None }
    }

    fn connect(&mut self, ctx: &egui::Context) {
        self.failed = None;
        let program = std::env::current_exe().unwrap_or_default().with_file_name("luna_brain.exe");
        let mut command = Command::new(program);
        command.args(["--spotify", self.client.trim()]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        match win::spawn(&mut command) {
            Ok(mut child) => {
                let (mut out, ctx, (send, end)) = (child.stdout.take().unwrap(), ctx.clone(), channel());
                std::thread::spawn(move || {
                    let mut text = String::new();
                    let _ = out.read_to_string(&mut text);
                    let v: Value = serde_json::from_str(&text).unwrap_or_default();
                    let _ = send.send(v["spotify"].as_str().unwrap_or("fell").to_string());
                    ctx.request_repaint();
                });
                self.login = Some(Login { child, end });
            }
            Err(_) => self.failed = Some("fell".into()),
        }
    }

    #[cfg(test)]
    pub fn failed(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    pub fn update(&mut self) {
        if let Some(end) = self.login.as_ref().and_then(|l| l.end.try_recv().ok()) {
            self.login = None;
            self.access = vault::read(&self.name);
            self.failed = Some(end).filter(|e| e != "connected");
        }
    }
}

fn why(failed: &str, lang: Language) -> &'static str {
    let (en, pt) = match failed {
        "client" => {
            ("The Client ID has 32 letters and numbers. Copy it again.", "O Client ID tem 32 letras e números. Copie de novo.")
        }
        "denied" => ("You did not allow it in the browser.", "Você não autorizou no navegador."),
        "late" => ("Nobody logged in, and Luna stopped waiting.", "Ninguém entrou na conta, e a Luna parou de esperar."),
        "offline" => {
            ("Could not reach Spotify. Is there internet?", "Não consegui falar com o Spotify. A internet está funcionando?")
        }
        "refused" => (
            "Spotify did not take it. Check the Client ID and the Redirect URI of your app.",
            "O Spotify não aceitou. Confira o Client ID e o Redirect URI do seu aplicativo.",
        ),
        "vault" => ("Windows did not let Luna keep the access.", "O Windows não deixou guardar o acesso."),
        _ => ("The login did not work. Try again.", "O login não funcionou. Tente de novo."),
    };
    lang.pick(en, pt)
}

impl App {
    pub fn spotify(&mut self, ui: &mut Ui) {
        let small = |text: &str| RichText::new(text).size(12.5).weak();
        ui.heading("Spotify");
        ui.label(small(self.say(
            "To play by the name, as in \"toca Gal Costa\". It takes a Premium account. Pausing and skipping work without it.",
            "Para tocar pelo nome, como em \"toca Gal Costa\". Precisa de uma conta Premium. Pausar e pular funcionam sem isto.",
        )));
        ui.add_space(4.0);
        if self.spotify.login.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(self.say(
                    "Log in to Spotify in the browser that has just opened.",
                    "Entre na sua conta do Spotify, no navegador que abriu.",
                ));
                if ui.button(self.say("Cancel", "Cancelar")).clicked() {
                    self.spotify.login = None;
                }
            });
            return;
        }
        let days = self.spotify.access.as_ref().map(Access::days_left);
        match days {
            Some(0) => {
                let text = self.say("The access is over: log in again.", "O acesso venceu: entre de novo.");
                ui.colored_label(ui.visuals().warn_fg_color, text);
            }
            Some(days) => {
                let text = self.lang.pick(
                    "Connected. You will have to log in again in {} day(s).",
                    "Conectado. Você vai precisar entrar de novo daqui a {} dia(s).",
                );
                ui.label(text.replace("{}", &days.to_string()));
            }
            None => self.spotify_steps(ui),
        }
        if days.is_some_and(|d| d > 0) && self.spotify.access.as_ref().is_some_and(|a| !a.is_whole()) {
            let text = self.say(
                "To like songs and to use your playlists, log in again once.",
                "Para curtir músicas e usar as suas playlists, entre de novo uma vez.",
            );
            ui.colored_label(ui.visuals().warn_fg_color, text);
        }
        if let Some(failed) = &self.spotify.failed {
            ui.colored_label(ui.visuals().error_fg_color, why(failed, self.lang));
        }
        ui.horizontal(|ui| {
            let text =
                if days.is_some() { self.say("Log in again", "Entrar de novo") } else { self.say("Connect", "Conectar") };
            if ui.add_enabled(!self.spotify.client.trim().is_empty(), Button::new(text)).clicked() {
                self.spotify.connect(ui.ctx());
            }
            if days.is_some() && ui.button(self.say("Disconnect", "Desconectar")).clicked() {
                vault::forget(&self.spotify.name);
                self.spotify = Spotify::new(&self.spotify.name);
            }
        });
    }

    /// What the user has to do before the first time.
    fn spotify_steps(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(self.say(
                "1. Create an app in the panel of Spotify, with \"Web API\":",
                "1. Crie um aplicativo no painel do Spotify, com \"Web API\":",
            ));
            if ui.button(self.say("Open the panel", "Abrir o painel")).clicked() {
                win::open_page(PANEL);
            }
        });
        ui.horizontal(|ui| {
            ui.label(self.say("2. In Redirect URIs, write:", "2. Em Redirect URIs, escreva:"));
            ui.monospace(ADDRESS);
            if ui.button(self.say("Copy", "Copiar")).clicked() {
                ui.ctx().copy_text(ADDRESS.into());
            }
        });
        ui.horizontal(|ui| {
            let label = ui.label(self.say("3. Paste its Client ID here:", "3. Cole aqui o Client ID dele:"));
            ui.add(TextEdit::singleline(&mut self.spotify.client).desired_width(280.0)).labelled_by(label.id);
        });
        ui.label(RichText::new(self.say(
            "The Client Secret is not needed: do not paste it anywhere. The rules of Spotify do not allow voice control, so they \
             may cut the access of your app.",
            "O Client Secret não é necessário: não cole em lugar nenhum. As regras do Spotify não permitem controle por voz, então \
             ele pode cortar o acesso do seu aplicativo.",
        )).size(12.5).weak());
    }
}
