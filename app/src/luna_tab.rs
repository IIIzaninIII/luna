//! The tab of Luna: the model to download, or the button that starts it and what was said.

use eframe::egui::{self, Align, Button, Checkbox, Color32, Layout, ProgressBar, RichText, ScrollArea, Ui, vec2};

use crate::App;
use crate::engine::{Model, Status};
use crate::models::{Download, Failure, MODELS, installed};
use crate::win;

const VISUAL_CPP: &str = "https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist";

const GREEN: Color32 = Color32::from_rgb(70, 175, 95);
const YELLOW: Color32 = Color32::from_rgb(225, 170, 50);
const RED: Color32 = Color32::from_rgb(215, 80, 75);

impl App {
    /// "3,1 GB".
    fn gigabytes(&self, bytes: u64) -> String {
        let text = format!("{:.1} GB", bytes as f64 / 1e9);
        self.lang.number(text)
    }

    /// A large button, and whether it was pressed.
    fn big(ui: &mut Ui, text: &str) -> bool {
        let width = if text.len() > 12 { 180.0 } else { 130.0 };
        ui.add_sized([width, 36.0], Button::new(RichText::new(text).strong().size(16.0))).clicked()
    }

    pub fn luna(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        if !self.has_visual_cpp {
            self.visual_cpp(ui);
        }
        // while it is open, what it opened with is what counts
        if self.more_models || !self.engine.on() && self.model_missing() {
            self.models(ui);
        } else {
            self.control(ui);
            if let Some(d) = &self.download {
                let text = format!("{} {:.0}%", self.say("Downloading a model:", "Baixando um modelo:"), 100.0 * d.progress().0);
                self.more_models |= ui.link(text).clicked();
            } else if MODELS.iter().any(|m| !installed(&self.home, m.name)) {
                self.more_models |= ui.link(self.say("Download another speech model", "Baixar outro modelo de voz")).clicked();
            }
            ui.separator();
            self.said(ui);
        }
    }

    fn visual_cpp(&mut self, ui: &mut Ui) {
        let text = self.say(
            "The Visual C++ Redistributable (x64), from Microsoft, is missing or old. Luna does not open without it.",
            "O Visual C++ Redistributable (x64), da Microsoft, está faltando ou é antigo. Sem ele, a Luna não abre.",
        );
        ui.colored_label(ui.visuals().warn_fg_color, text);
        ui.horizontal(|ui| {
            if ui.button(self.say("Open Microsoft's page", "Abrir a página da Microsoft")).clicked() {
                win::open_page(VISUAL_CPP);
            }
            if ui.button(self.say("I installed it", "Já instalei")).clicked() {
                self.has_visual_cpp = win::has_visual_cpp();
            }
        });
        ui.separator();
    }

    fn models(&mut self, ui: &mut Ui) {
        ui.heading(self.say("Speech models", "Modelos de voz"));
        let why = self.say(
            "They turn what you say into text, in this computer. Mark the ones to download: one is enough, and with both you \
             change from one to the other in the settings.",
            "Eles transformam o que você fala em texto, neste computador. Marque os que quer baixar: um já basta, e com os \
             dois você troca de um para o outro nas configurações.",
        );
        ui.label(why);
        ui.add_space(10.0);
        let about = [
            self.say("The one that gets more right. Uses 3.8 GB of memory.", "O que acerta mais. Usa 3,8 GB de memória."),
            self.say(
                "Lighter: uses 0.9 GB of memory, with about twice the errors.",
                "Mais leve: usa 0,9 GB de memória, com cerca do dobro de erros.",
            ),
        ];
        let title = [self.say("Complete", "Completo"), self.say("Light", "Leve")];
        let missing = self.model_missing();
        ui.add_enabled_ui(self.download.is_none(), |ui| {
            for (i, model) in MODELS.iter().enumerate() {
                let here = installed(&self.home, model.name);
                ui.horizontal(|ui| {
                    if here {
                        let text = format!("{} ({})", title[i], self.say("already here", "já está aqui"));
                        ui.add_enabled(false, Checkbox::new(&mut true, RichText::new(text).strong()));
                        if missing && ui.button(self.say("Use this one", "Usar este")).clicked() {
                            self.use_model(model.name);
                        }
                    } else {
                        let text = format!("{} ({})", title[i], self.gigabytes(model.size()));
                        ui.checkbox(&mut self.marked[i], RichText::new(text).strong());
                    }
                });
                ui.horizontal(|ui| {
                    ui.add_space(24.0);
                    ui.label(RichText::new(about[i]).weak());
                });
                ui.add_space(8.0);
            }
        });
        ui.add_space(6.0);
        if let Some(d) = &self.download {
            let (part, checking) = d.progress();
            let what = if checking {
                self.say("Checking the file...", "Conferindo o arquivo...").to_string()
            } else {
                let here = (part as f64 * d.size() as f64) as u64;
                format!("{} / {}", self.gigabytes(here), self.gigabytes(d.size()))
            };
            ui.add(ProgressBar::new(part).show_percentage());
            ui.horizontal(|ui| {
                ui.label(what);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(self.say("Stop the download", "Parar o download")).clicked() {
                        d.cancel();
                    }
                });
            });
            return;
        }
        let models: Vec<_> = MODELS.iter().enumerate().filter(|(i, m)| self.marked[*i] && !installed(&self.home, m.name)).collect();
        let size: u64 = models.iter().map(|(_, m)| m.size()).sum();
        ui.horizontal(|ui| {
            let mut text = self.say("Download", "Baixar").to_string();
            if size > 0 {
                text += &format!(" ({})", self.gigabytes(size));
            }
            if ui.add_enabled_ui(size > 0, |ui| Self::big(ui, &text)).inner {
                let ctx = ui.ctx().clone();
                self.failure = None;
                let models = models.into_iter().map(|(_, m)| m).collect();
                self.download = Some(Download::start(&self.home, models, move || ctx.request_repaint()));
            }
            if !missing && ui.button(self.say("Back", "Voltar")).clicked() {
                self.more_models = false;
            }
        });
        if let Some(failure) = &self.failure {
            ui.add_space(8.0);
            let text = match failure {
                Failure::Canceled => return,
                Failure::NoSpace(bytes) => {
                    format!("{} {}.", self.say("Not enough room in the disk. Free", "Falta espaço no disco. Libere"), self.gigabytes(*bytes))
                }
                Failure::Other(e) => {
                    let again = self.say(
                        "It did not work. Try again: what was already downloaded is kept.",
                        "Não deu certo. Tente de novo: o que já foi baixado é aproveitado.",
                    );
                    format!("{again}\n{e}")
                }
            };
            ui.colored_label(ui.visuals().error_fg_color, text);
        }
    }

    /// The color, what it is doing, and what to do about it.
    fn status(&self) -> (Color32, String, &'static str) {
        let grey = Color32::GRAY;
        let (color, text, help) = match &self.engine.heard.status {
            Status::Stopped => (grey, self.say("Stopped", "Parada"), ""),
            Status::Loading => (YELLOW, self.say("Opening...", "Abrindo..."), ""),
            Status::Listening => {
                (GREEN, self.say("Listening: say \"ei luna\" and a command", "Ouvindo: diga \"ei luna\" e um comando"), "")
            }
            Status::FollowUp => (GREEN, self.say("Go on, with no \"ei luna\"...", "Pode continuar, sem \"ei luna\"..."), ""),
            Status::Hearing => (GREEN, self.say("Go on...", "Pode falar..."), ""),
            Status::Writing => (YELLOW, self.say("Writing...", "Escrevendo..."), ""),
            Status::Thinking => (YELLOW, self.say("Thinking...", "Pensando..."), ""),
            Status::NoMicrophone => (
                RED,
                self.say("No microphone", "Sem microfone"),
                self.say(
                    "See if it is connected, or choose another in the settings. Luna keeps trying.",
                    "Veja se ele está conectado, ou escolha outro nas configurações. A Luna continua tentando.",
                ),
            ),
            Status::AlreadyRunning => (
                RED,
                self.say("Luna is already open", "A Luna já está aberta"),
                self.say("Close the other one, in a window or in a task.", "Feche a outra, em uma janela ou em uma tarefa."),
            ),
            Status::Failed(e) => return (RED, format!("{} {e}", self.say("Luna ended:", "A Luna fechou:")), ""),
        };
        (color, text.into(), help)
    }

    fn control(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if self.engine.on() {
                if Self::big(ui, self.say("Stop", "Parar")) {
                    self.engine.stop();
                }
            } else if Self::big(ui, self.say("Start", "Iniciar")) {
                self.start(ui.ctx());
            }
            let (color, text, _) = self.status();
            let (dot, _) = ui.allocate_exact_size(vec2(16.0, 16.0), egui::Sense::hover());
            ui.painter().circle_filled(dot.center(), 6.0, color);
            ui.add(egui::Label::new(RichText::new(text).size(16.0)).wrap());
        });
        if self.engine.heard.alarm && Self::big(ui, self.say("Stop the alarm", "Parar o alarme")) {
            self.engine.quiet();
        }
        let (.., help) = self.status();
        if !help.is_empty() {
            ui.label(help);
        }
        if self.engine.on() && !self.engine.heard.microphone.is_empty() {
            ui.label(RichText::new(format!("{}: {}", self.say("Microphone", "Microfone"), self.engine.heard.microphone)).weak());
        }
        let few = match self.engine.heard.model {
            Model::Fine => "",
            Model::Loading => self.say(
                "The language model is opening. Until then, only the simplest requests.",
                "O modelo de linguagem está abrindo. Até lá, só os pedidos mais simples.",
            ),
            Model::Small => self.say(
                "There is little free memory: the smaller language model is open, which takes longer to answer.",
                "Há pouca memória livre: abri o modelo de linguagem menor, que demora mais para responder.",
            ),
            Model::Closed => self.say(
                "The language model is closed, to leave the GPU free. It opens again when you call Luna, out of full screen.",
                "O modelo de linguagem está fechado, para deixar a placa de vídeo livre. Ele volta quando você chamar a Luna, fora da tela cheia.",
            ),
            Model::Missing => self.say(
                "The language model is not here: only the simplest requests.",
                "O modelo de linguagem não está aqui: só os pedidos mais simples.",
            ),
            Model::Failed => self.say(
                "The language model did not open: only the simplest requests. The reason is in Details.",
                "O modelo de linguagem não abriu: só os pedidos mais simples. O motivo está em Detalhes.",
            ),
        };
        if self.engine.heard.model == Model::Failed {
            ui.colored_label(ui.visuals().warn_fg_color, few);
        } else if !few.is_empty() {
            ui.label(RichText::new(few).weak());
        }
        if self.engine.heard.mute {
            let mute = self.say(
                "No sound at all comes from the microphone. See if it is on mute.",
                "Não vem som nenhum do microfone. Veja se ele está no mudo.",
            );
            ui.colored_label(ui.visuals().warn_fg_color, mute);
        }
        ui.add_space(4.0);
    }

    fn said(&mut self, ui: &mut Ui) {
        let heard = &self.engine.heard;
        if !heard.log.is_empty() {
            let title = self.say("Details", "Detalhes");
            egui::CollapsingHeader::new(title).id_salt("details").show(ui, |ui| {
                ScrollArea::vertical().id_salt("log").max_height(150.0).stick_to_bottom(true).auto_shrink([false, true]).show(ui, |ui| {
                    heard.log.iter().for_each(|l| {
                        ui.label(RichText::new(l).size(12.0).weak());
                    });
                });
            });
            ui.separator();
        }
        if heard.entries.is_empty() && heard.partial.is_empty() {
            let nothing = self.say(
                "What you say to Luna and what she answers appear here, and are gone when this window closes.",
                "O que você disser à Luna e o que ela responder aparecem aqui, e somem quando esta janela fecha.",
            );
            ui.label(RichText::new(nothing).weak());
            return;
        }
        ScrollArea::vertical().id_salt("said").stick_to_bottom(true).auto_shrink(false).show(ui, |ui| {
            for e in &heard.entries {
                ui.horizontal_top(|ui| {
                    if e.answer {
                        // the color of the moon, or a darker one where the window is light
                        let moon = if ui.visuals().dark_mode { YELLOW } else { Color32::from_rgb(150, 95, 0) };
                        let name = ui.label(RichText::new("Luna").color(moon));
                        // as wide as the time, for what was said and the answer to start at the same place
                        let time = egui::WidgetText::from(&e.time).into_galley(ui, None, f32::INFINITY, egui::TextStyle::Body);
                        ui.add_space(time.size().x - name.rect.width());
                    } else {
                        ui.label(RichText::new(&e.time).weak());
                    }
                    let text = match &e.text {
                        Ok(text) => text.clone(),
                        Err(s) => format!("{} {}", self.say("Command of", "Comando de"), self.lang.number(format!("{s:.1} s"))),
                    };
                    let mut text = RichText::new(text).size(16.0);
                    if e.doubtful || e.ignored {
                        text = text.weak().italics();
                    }
                    let r = ui.add(egui::Label::new(text).wrap());
                    if e.ignored {
                        let why = "Nobody called Luna, and she took this for the TV or for somebody else's.";
                        r.on_hover_text(self.say(why, "Ninguém chamou a Luna, e ela achou que isto era da TV ou de outra pessoa."));
                    } else if e.doubtful {
                        r.on_hover_text(self.say("Luna is not sure of this text.", "A Luna não tem certeza deste texto."));
                    }
                });
                if e.answer {
                    ui.add_space(8.0);
                }
            }
            if !heard.partial.is_empty() {
                ui.label(RichText::new(format!("{}...", heard.partial)).size(16.0).weak());
            }
        });
    }
}
