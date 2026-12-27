//! The tab of Luna: the models to download, or the button that starts it and what was said.

use std::path::Path;
use std::sync::mpsc::channel;

use luna_common::llms::{self, LLMS, Llm, Wrong, llama};
use luna_common::settings::AUTO;

use eframe::egui::{self, Align, Button, Checkbox, Color32, Layout, ProgressBar, RichText, ScrollArea, Ui, vec2};

use crate::App;
use crate::engine::{Kept, Model, Status};
use crate::models::{Download, Failure, Item, MODELS, What, installed, suggested};
use crate::win;

const VISUAL_CPP: &str = "https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist";

/// In minutes, as it is not more exact than that.
fn time_left(seconds: u64) -> String {
    match seconds.div_ceil(60) {
        0 | 1 => "1 min".into(),
        m @ 2..60 => format!("{m} min"),
        m => format!("{} h {:02} min", m / 60, m % 60),
    }
}

#[test]
fn how_long() {
    assert_eq!([0, 61, 3540, 3541, 14_000].map(time_left), ["1 min", "2 min", "59 min", "1 h 00 min", "3 h 54 min"]);
}

/// The oldest one that CUDA 13 takes.
const DRIVER: u32 = 580;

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
            } else if self.brain_missing() {
                self.more_models |= ui.link(self.say("Download a language model", "Baixar um modelo de linguagem")).clicked();
            } else {
                self.more_models |= ui.link(self.say("Download other models", "Baixar outros modelos")).clicked();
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
        // always in sight, however long the list is
        egui::Panel::bottom("download").show(ui, |ui| {
            ui.add_space(6.0);
            self.downloading(ui);
            ui.add_space(4.0);
        });
        ScrollArea::vertical().id_salt("models").auto_shrink(false).show(ui, |ui| {
            // room for the scroll bar
            let room = egui::Margin { right: 14, ..Default::default() };
            egui::Frame::NONE.inner_margin(room).show(ui, |ui| {
                ui.add_enabled_ui(self.download.is_none(), |ui| {
                    self.speech_models(ui);
                    if self.state.saved_flag("text") {
                        ui.separator();
                        self.llms(ui);
                    }
                });
            });
        });
    }

    fn speech_models(&mut self, ui: &mut Ui) {
        ui.heading(self.say("Speech models", "Modelos de voz"));
        let why = self.say(
            "They turn what you say into text, in this computer. One is enough: with both, you change from one to the other in \
             the settings.",
            "Eles transformam o que você fala em texto, neste computador. Um já basta: com os dois, você troca de um para o \
             outro nas configurações.",
        );
        ui.label(why);
        ui.add_space(8.0);
        let about = [
            self.say("The one that gets more right. Uses 3.8 GB of memory.", "O que acerta mais. Usa 3,8 GB de memória."),
            self.say(
                "Lighter: uses 0.9 GB of memory, with about twice the errors.",
                "Mais leve: usa 0,9 GB de memória, com cerca do dobro de erros.",
            ),
        ];
        let title = [self.say("Complete", "Completo"), self.say("Light", "Leve")];
        let missing = self.model_missing();
        for (i, model) in MODELS.iter().enumerate() {
            let here = installed(&self.home, model.name);
            ui.horizontal(|ui| {
                if here {
                    self.already(ui, title[i]);
                    if missing && ui.button(self.say("Use this one", "Usar este")).clicked() {
                        self.use_model(model.name);
                    }
                } else {
                    let text = format!("{} ({})", title[i], self.gigabytes(model.size()));
                    ui.checkbox(&mut self.marked[i], RichText::new(text).strong());
                }
            });
            Self::about(ui, about[i], false);
            ui.add_space(6.0);
        }
    }

    fn already(&self, ui: &mut Ui, title: &str) {
        let text = format!("{title} ({})", self.say("already here", "já está aqui"));
        ui.add_enabled(false, Checkbox::new(&mut true, RichText::new(text).strong()));
    }

    /// Under what it is about.
    fn about(ui: &mut Ui, text: &str, warn: bool) {
        let color = if warn { ui.visuals().warn_fg_color } else { ui.visuals().weak_text_color() };
        ui.horizontal(|ui| {
            ui.add_space(24.0);
            ui.add(egui::Label::new(RichText::new(text).color(color)).wrap());
        });
    }

    fn llms(&mut self, ui: &mut Ui) {
        ui.heading(self.say("Language models", "Modelos de linguagem"));
        let why = self.say(
            "They understand what you ask and answer, in this computer. Without one, Luna only does the simplest requests. They \
             need an NVIDIA card.",
            "Eles entendem o que você pede e respondem, neste computador. Sem um deles, a Luna só faz os pedidos mais simples. \
             Precisam de uma placa de vídeo NVIDIA.",
        );
        ui.label(why);
        if let Some(m) = &self.machine {
            let warning = if suggested(m).is_none() {
                self.say(
                    "I did not find an NVIDIA card with 8 GB or more: they may not open, or be very slow.",
                    "Não encontrei uma placa NVIDIA com 8 GB ou mais: eles podem não abrir ou ficar muito lentos.",
                )
            } else if m.driver < DRIVER {
                self.say(
                    "The driver of the NVIDIA card is old. Update it, or they may not open.",
                    "O driver da placa NVIDIA é antigo. Atualize, ou eles podem não abrir.",
                )
            } else {
                ""
            };
            if !warning.is_empty() {
                ui.colored_label(ui.visuals().warn_fg_color, warning);
            }
        }
        ui.add_space(8.0);
        let both = self.say(
            "With both, Luna uses the smaller one when there is little free memory.",
            "Com os dois, a Luna usa o menor quando há pouca memória livre.",
        );
        let measured = self.say(
            "The numbers under each model were measured on a computer with an RTX 4070 Ti of 12 GB and 32 GB of RAM, with 160 test \
             requests. On yours, the time and the memory may be others.",
            "Os números de cada modelo foram medidos num computador com uma RTX 4070 Ti de 12 GB e 32 GB de RAM, com 160 pedidos de \
             teste. No seu, o tempo e a memória podem ser outros.",
        );
        ui.label(RichText::new(measured).weak());
        ui.add_space(8.0);
        for (i, model) in LLMS.iter().enumerate().filter(|(_, m)| m.recommended()) {
            self.llm_row(ui, i, model);
        }
        Self::about(ui, both, false);
        ui.add_space(6.0);
        let title = self.say("Experimental", "Experimentais");
        ui.collapsing(title, |ui| {
            let why = self.say(
                "The others that were compared, for who wants to try them. Only the two above are tested again in each version.",
                "Os outros que foram comparados, para quem quiser testar. Só os dois de cima são testados de novo a cada versão.",
            );
            ui.label(RichText::new(why).weak());
            ui.add_space(6.0);
            for (i, model) in LLMS.iter().enumerate().filter(|(_, m)| !m.recommended()) {
                self.llm_row(ui, i, model);
            }
        });
        ui.add_space(6.0);
        self.own_rows(ui);
    }

    /// The models that the user already had.
    fn own_rows(&mut self, ui: &mut Ui) {
        ui.label(RichText::new(self.say("Yours", "Seus modelos")).strong());
        let why = self.say(
            "Any other model in a .gguf file, used from where it is. It has to know how to call tools, and nobody measured it with \
             Luna: it may get requests wrong. What cannot be undone still asks first.",
            "Qualquer outro modelo em arquivo .gguf, usado de onde ele está. Ele precisa saber usar ferramentas, e não foi medido com \
             a Luna: pode errar pedidos. O que não tem volta continua pedindo confirmação.",
        );
        ui.label(RichText::new(why).weak());
        for file in self.own_llms() {
            ui.horizontal_wrapped(|ui| {
                let used = self.state.saved_text("llm") == file;
                let about = if !Path::new(&file).is_file() {
                    self.say(" (the file is not there anymore)", " (o arquivo não está mais lá)")
                } else if used {
                    self.say(" (in use)", " (em uso)")
                } else {
                    ""
                };
                ui.label(format!("{}{about}", llms::title(&file))).on_hover_text(&file);
                if about.is_empty() && ui.button(self.say("Use this one", "Usar este")).clicked() {
                    self.use_llm(ui.ctx(), &file);
                }
                if ui.button(self.say("Take from the list", "Tirar da lista")).clicked() {
                    self.forget_llm(ui.ctx(), &file);
                }
            });
        }
        let text = self.say("Add a model from this computer...", "Adicionar um modelo do computador...");
        if ui.add_enabled(self.picking.is_none(), egui::Button::new(text)).clicked() {
            let ((send, file), ctx) = (channel(), ui.ctx().clone());
            let kind = self.say("Language models (*.gguf)", "Modelos de linguagem (*.gguf)");
            (self.picking, self.wrong) = (Some(file), None);
            std::thread::spawn(move || {
                let _ = send.send(win::pick_file(kind, "*.gguf"));
                ctx.request_repaint();
            });
        }
        if let Some(wrong) = &self.wrong {
            let text = match wrong {
                Wrong::NotGguf => self.say("This file is not a model in GGUF.", "Este arquivo não é um modelo em GGUF.").to_string(),
                Wrong::Vision => {
                    let text = self.say(
                        "This file is only the part that sees images. Choose the one of the model.",
                        "Este arquivo é só a parte que vê imagens. Escolha o do modelo.",
                    );
                    text.to_string()
                }
                Wrong::Missing(name) => {
                    format!("{} {name}", self.say("The model comes in pieces, and this one is missing:", "O modelo vem em partes, e falta esta:"))
                }
            };
            ui.colored_label(ui.visuals().error_fg_color, text);
        }
    }

    fn llm_row(&mut self, ui: &mut Ui, i: usize, model: &'static Llm) {
        let here = model.installed(&self.home);
        ui.horizontal(|ui| {
            if here {
                self.already(ui, model.title);
                let used = self.state.saved_text("llm") == model.name;
                // by itself it already uses these two
                let auto = model.recommended() && self.state.saved_text("llm") == AUTO;
                if !auto && !used && ui.button(self.say("Use this one", "Usar este")).clicked() {
                    self.use_llm(ui.ctx(), model.name);
                }
            } else {
                let text = format!("{} ({})", model.title, self.gigabytes(model.size()));
                ui.checkbox(&mut self.marked_llms[i], RichText::new(text).strong());
            }
        });
        let number = |n: f32| self.lang.number(format!("{n:.1}"));
        let numbers = format!(
            "{:.0}% {}, {} s {}. {} GB {}, {} GB {}.",
            model.right,
            self.say("right", "de acerto"),
            number(model.seconds),
            self.say("to decide", "para decidir"),
            number(model.gpu),
            self.say("of the card", "da placa"),
            number(model.memory),
            self.say("of memory", "de memória"),
        );
        Self::about(ui, &numbers, false);
        if self.machine.is_some_and(|m| model.memory + 6.0 > m.memory) {
            let text = self.say("It takes more memory than this computer has.", "Usa mais memória do que este computador tem.");
            Self::about(ui, text, true);
        }
        if model.own_license && !here {
            ui.horizontal(|ui| {
                ui.add_space(24.0);
                let text = self.say("I read and accept its license", "Li e aceito a licença dele");
                ui.checkbox(&mut self.accepted[i], text);
                if ui.link(self.say("read it", "ler")).clicked() {
                    win::open_page(&format!("https://huggingface.co/{}", model.repo));
                }
            });
        }
        ui.add_space(6.0);
    }

    /// What is marked and not here, with llama.cpp if it is needed.
    pub fn wanted(&self) -> Vec<Item> {
        let speech = MODELS.iter().enumerate().filter(|(i, m)| self.marked[*i] && !installed(&self.home, m.name));
        let mut items: Vec<Item> = speech.map(|(_, m)| Item::speech(m)).collect();
        if !self.state.saved_flag("text") {
            return items;
        }
        let marked = LLMS.iter().enumerate().filter(|(i, m)| self.marked_llms[*i] && !m.installed(&self.home));
        let llms: Vec<Item> = marked.map(|(_, m)| Item::llm(m)).collect();
        if llama(&self.home).is_none() && (!llms.is_empty() || self.any_llm()) {
            items.push(Item::llama());
        }
        items.extend(llms);
        items
    }

    fn downloading(&mut self, ui: &mut Ui) {
        if let Some(d) = &self.download {
            let (part, checking) = d.progress();
            let what = if checking {
                self.say("Checking the file...", "Conferindo o arquivo...").to_string()
            } else {
                let here = (part as f64 * d.size() as f64) as u64;
                format!("{} / {}", self.gigabytes(here), self.gigabytes(d.size()))
            };
            ui.add(ProgressBar::new(part).show_percentage());
            if !checking {
                let text = d.pace().map_or(self.say("Waiting for the connection...", "Esperando a conexão...").into(), |(speed, left)| {
                    let left = format!("{} {}", self.say("Time left:", "Tempo restante:"), time_left(left));
                    let number = |n: f64| self.lang.number(format!("{n:.1}"));
                    format!("{} Mb/s ({} MB/s). {left}", number(speed as f64 / 125e3), number(speed as f64 / 1e6))
                });
                ui.label(text);
            }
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
        let items = self.wanted();
        let size: u64 = items.iter().map(Item::size).sum();
        let refused = LLMS.iter().enumerate().any(|(i, m)| {
            m.own_license && self.marked_llms[i] && !self.accepted[i] && !m.installed(&self.home)
        });
        if items.iter().any(|i| i.what == What::Llama) {
            let text = self.say(
                "With llama.cpp, the program that runs the language models (0.7 GB).",
                "Vem junto o llama.cpp, o programa que roda os modelos de linguagem (0,7 GB).",
            );
            ui.label(RichText::new(text).weak());
        }
        ui.horizontal(|ui| {
            let mut text = self.say("Download", "Baixar").to_string();
            if size > 0 {
                text += &format!(" ({})", self.gigabytes(size));
            }
            if ui.add_enabled_ui(size > 0 && !refused, |ui| Self::big(ui, &text)).inner {
                let ctx = ui.ctx().clone();
                self.failure = None;
                let mbps = self.state.saved_number("download-mbps");
                self.download = Some(Download::start(&self.home, items, mbps, move || ctx.request_repaint()));
            }
            if !self.model_missing() && ui.button(self.say("Back", "Voltar")).clicked() {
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
            Model::Instead => self.say(
                "The language model did not open: another one is in its place. The reason is in Details.",
                "O modelo de linguagem não abriu: outro está no lugar dele. O motivo está em Detalhes.",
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
        let mut undo = None;
        ScrollArea::vertical().id_salt("said").stick_to_bottom(true).auto_shrink(false).show(ui, |ui| {
            for (i, e) in heard.entries.iter().enumerate() {
                if let (Some(kept), Ok(text)) = (e.kept, &e.text) {
                    let what = match kept {
                        Kept::New => self.say("Kept in the memory:", "Guardei na memória:"),
                        Kept::Corrected => self.say("Corrected in the memory:", "Corrigi na memória:"),
                        Kept::Undone => self.say("Undone:", "Desfeito:"),
                    };
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(format!("{what} \"{text}\"")).weak());
                        if kept != Kept::Undone && ui.push_id(i, |ui| ui.small_button(self.say("Undo", "Desfazer"))).inner.clicked() {
                            undo = Some(i);
                        }
                    });
                    ui.add_space(8.0);
                    continue;
                }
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
        if let Some(entry) = undo.and_then(|i| self.engine.heard.entries.get_mut(i))
            && let Ok(text) = &entry.text
            && self.memory.undo(text)
        {
            entry.kept = Some(Kept::Undone);
        }
    }
}
