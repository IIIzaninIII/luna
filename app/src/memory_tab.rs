//! The tab of the memory: what Luna was told to remember, and what she may keep. Each change is saved at once, and
//! `luna_brain` reads it before the next request.

use std::path::Path;
use std::time::{Duration, Instant};

use eframe::egui::{self, Align, Button, ComboBox, Label, Layout, RichText, TextEdit, Ui};
use luna_common::memory::{Fact, KINDS, May, Rules, SUBJECTS, Store, tidy};
use luna_common::process::local_time;
use luna_common::text::plain;

use crate::App;
use crate::texts::{self, Language};

/// How often it looks for what Luna kept meanwhile.
const LOOKS: Duration = Duration::from_secs(1);

/// A fact while it is changed.
struct Editing {
    old: Fact,
    text: String,
    subject: usize,
    kind: Option<usize>,
}

/// What waits for an answer.
enum Asking {
    /// All of it.
    Erase,
    /// To let in what is kept as common text: the key and the choice.
    Open(String, &'static str),
    /// These are there, and could not enter anymore.
    Rest(Vec<Fact>),
}

pub struct MemoryTab {
    store: Store,
    looked: Instant,
    editing: Option<Editing>,
    /// The last one that was deleted, only while the window is open.
    deleted: Option<Fact>,
    asking: Option<Asking>,
    /// The next one to block.
    word: String,
    message: Option<Result<String, String>>,
}

impl MemoryTab {
    pub fn new(home: &Path) -> MemoryTab {
        MemoryTab {
            store: Store::open(Some(home.join("memory"))),
            looked: Instant::now(),
            editing: None,
            deleted: None,
            asking: None,
            word: String::new(),
            message: None,
        }
    }
}

impl MemoryTab {
    /// Takes out what Luna kept alone, and what it corrected is there again. False: it could not be saved.
    pub fn undo(&mut self, text: &str) -> bool {
        let done = self.store.change(|facts| {
            // it may have been deleted, or changed, since
            if let Some(i) = facts.iter().position(|f| f.text == text) {
                let gone = facts.remove(i);
                facts.extend(gone.before.map(|b| *b));
            }
        });
        self.message = done.err().map(Err);
        self.message.is_none()
    }
}

/// What may be done to a fact, for after all of them are drawn.
enum Do {
    Edit(Fact),
    Delete(Fact),
    Undo(Fact),
}

impl App {
    #[cfg(test)]
    pub fn memory_facts(&self) -> Vec<String> {
        self.memory.store.facts().iter().map(|f| f.text.clone()).collect()
    }

    fn rules(&self) -> Rules {
        Rules::read(self.state.saved())
    }

    pub fn memory(&mut self, ui: &mut Ui) {
        if self.memory.looked.elapsed() > LOOKS {
            self.memory.looked = Instant::now();
            if let Err(e) = self.memory.store.refresh() {
                self.memory.message = Some(Err(e));
            }
            if self.memory.editing.as_ref().is_some_and(|e| !self.memory.store.facts().contains(&e.old)) {
                (self.memory.editing, self.memory.message) = (None, Some(Err(self.meanwhile())));
            }
        }
        ui.ctx().request_repaint_after(LOOKS);
        ui.add_enabled_ui(!self.state.broken, |ui| {
            let mut on = self.state.saved_flag("memory");
            if ui.checkbox(&mut on, self.say("Use the memory", "Usar a memória")).changed() {
                self.set("memory", on.into());
                // what the model is told changes too
                if self.memory.message.is_none() && self.reopen(ui.ctx()) {
                    self.memory.message = Some(Ok(self.say("Luna opened again.", "A Luna reabriu.").into()));
                }
            }
        });
        let help = if self.state.saved_flag("memory") && self.state.saved_flag("memory-alone") {
            self.say(
                "Luna keeps what matters by herself, and what you ask for: \"ei luna, lembra que...\".",
                "A Luna guarda sozinha o que importa, e o que você pedir: \"ei luna, lembra que...\".",
            )
        } else if self.state.saved_flag("memory") {
            self.say("Say \"ei luna, lembra que...\" and what it is.", "Diga \"ei luna, lembra que...\" e o que é.")
        } else {
            self.say(
                "Off, Luna neither uses nor keeps anything. What was kept stays here.",
                "Desligada, a Luna não usa nem guarda nada. O que já foi guardado continua aqui.",
            )
        };
        ui.label(RichText::new(help).size(12.5).weak());
        ui.separator();
        self.facts(ui);
        ui.separator();
        ui.add_enabled_ui(!self.state.broken, |ui| self.choices(ui));
        self.ask(ui.ctx());
    }

    fn set(&mut self, key: &str, value: serde_json::Value) {
        self.memory.message = self.state.save_one(key, value).err().map(Err);
    }

    fn facts(&mut self, ui: &mut Ui) {
        ui.heading(self.say("What she knows", "O que ela sabe"));
        ui.add_space(4.0);
        if let Some(message) = &self.memory.message {
            match message {
                Ok(text) => ui.label(text),
                Err(text) => ui.colored_label(ui.visuals().error_fg_color, text),
            };
            ui.add_space(4.0);
        }
        if let Some(gone) = self.memory.deleted.clone() {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("{} \"{}\".", self.say("Deleted:", "Apagado:"), gone.text));
                if ui.small_button(self.say("Undo", "Desfazer")).clicked() {
                    self.put_back(gone);
                }
            });
            ui.add_space(4.0);
        }
        if self.memory.store.facts().is_empty() {
            ui.label(RichText::new(self.say("Nothing yet.", "Nada ainda.")).weak());
            return;
        }
        let (mut todo, rules) = (None, self.rules());
        for (subject, (en, pt)) in texts::SUBJECTS.into_iter().enumerate() {
            let facts: Vec<Fact> = self.memory.store.facts().iter().filter(|f| f.subject == subject).cloned().collect();
            if facts.is_empty() {
                continue;
            }
            ui.label(RichText::new(self.say(en, pt)).strong());
            for (i, fact) in facts.into_iter().enumerate() {
                ui.push_id((subject, i), |ui| {
                    if self.memory.editing.as_ref().is_some_and(|e| e.old == fact) {
                        self.edit(ui);
                    } else if let Some(what) = self.fact(ui, fact, &rules) {
                        todo = Some(what);
                    }
                });
            }
            ui.add_space(6.0);
        }
        match todo {
            Some(Do::Edit(old)) => {
                (self.memory.message, self.memory.deleted) = (None, None);
                let (text, subject, kind) = (old.text.clone(), old.subject, old.mark);
                self.memory.editing = Some(Editing { old, text, subject, kind });
            }
            Some(Do::Delete(fact)) => {
                if self.replace(&fact, None) {
                    self.memory.deleted = Some(fact);
                }
            }
            Some(Do::Undo(fact)) => {
                if let Some(before) = fact.undone(&rules) {
                    self.replace(&fact, Some(before));
                }
            }
            None => {}
        }
        if ui.button(self.say("Delete everything...", "Apagar tudo...")).clicked() {
            self.memory.asking = Some(Asking::Erase);
        }
    }

    fn fact(&self, ui: &mut Ui, fact: Fact, rules: &Rules) -> Option<Do> {
        let mut todo = None;
        ui.horizontal_top(|ui| {
            let width = ui.available_width() - 140.0;
            ui.vertical(|ui| {
                ui.set_width(width);
                ui.add(Label::new(&fact.text).wrap());
                let mark = fact.mark.map(|k| format!("{}: {}", self.say("sensitive", "sensível"), self.kind(Some(k))));
                let until = Some(&fact.until).filter(|u| !u.is_empty());
                let until = until.map(|u| format!("{} {}", self.say("until", "vale até"), self.day(u)));
                let day = Some(self.day(&fact.day)).filter(|d| !d.is_empty());
                let about: Vec<String> = day.into_iter().chain(until).chain(mark).collect();
                if !about.is_empty() {
                    ui.label(RichText::new(about.join(" · ")).size(12.5).weak());
                }
                if let Some(before) = &fact.before {
                    ui.horizontal_wrapped(|ui| {
                        let text = format!("{} \"{}\"", self.say("before:", "antes:"), before.text);
                        ui.label(RichText::new(text).size(12.5).weak());
                        if rules.allows(before) && ui.small_button(self.say("Go back", "Voltar")).clicked() {
                            todo = Some(Do::Undo(fact.clone()));
                        }
                    });
                }
            });
            ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                if ui.small_button(self.say("Delete", "Apagar")).clicked() {
                    todo = Some(Do::Delete(fact.clone()));
                }
                if ui.small_button(self.say("Correct", "Corrigir")).clicked() {
                    todo = Some(Do::Edit(fact.clone()));
                }
            });
        });
        ui.add_space(4.0);
        todo
    }

    fn edit(&mut self, ui: &mut Ui) {
        let lang = self.lang;
        let Some(e) = self.memory.editing.as_mut() else { return };
        ui.add(TextEdit::multiline(&mut e.text).desired_rows(2).desired_width(f32::INFINITY));
        let kind = |k: Option<usize>| k.map_or(texts::COMMON, |k| texts::KINDS[k]);
        let pick = |(en, pt)| lang.pick(en, pt);
        ui.horizontal(|ui| {
            ComboBox::from_id_salt("subject").selected_text(pick(texts::SUBJECTS[e.subject])).show_ui(ui, |ui| {
                for (i, name) in texts::SUBJECTS.into_iter().enumerate() {
                    ui.selectable_value(&mut e.subject, i, pick(name));
                }
            });
            ComboBox::from_id_salt("kind").selected_text(pick(kind(e.kind))).show_ui(ui, |ui| {
                for k in std::iter::once(None).chain((0..KINDS.len()).map(Some)) {
                    ui.selectable_value(&mut e.kind, k, pick(kind(k)));
                }
            });
        });
        let (mut save, mut cancel) = (false, false);
        ui.horizontal(|ui| {
            save = ui.button(self.say("Save correction", "Salvar correção")).clicked();
            cancel = ui.button(self.say("Cancel", "Cancelar")).clicked();
        });
        ui.add_space(4.0);
        if save {
            self.correct();
        } else if cancel {
            (self.memory.editing, self.memory.message) = (None, None);
        }
    }

    /// What the user wrote, by the same rules as what Luna hears.
    fn correct(&mut self) {
        let Some(e) = &self.memory.editing else { return };
        let (rules, text) = (self.rules(), tidy(&e.text));
        let (may, kind, blocked) = rules.judge(&text, &[], e.kind.map_or("", |k| KINDS[k].0));
        let there = |f: &Fact| *f != e.old && plain(&f.text) == plain(&text);
        let wrong = if text.is_empty() {
            self.say("Write something, or delete it.", "Escreva algo, ou apague.").to_string()
        } else if blocked {
            self.say("Not saved: it has a word that you blocked.", "Não salvei: tem uma palavra que você bloqueou.").into()
        } else if may == May::Never {
            let why = self.say("is set to \"never\".", "está como \"nunca\".");
            format!("{} \"{}\" {why}", self.say("Not saved:", "Não salvei:"), self.kind(kind))
        } else if self.memory.store.facts().iter().any(there) {
            self.say("That is already there.", "Isso já está na memória.").into()
        } else {
            let t = local_time();
            let (subject, mark) = (e.subject, kind.filter(|_| may != May::Keep));
            let new = if text == e.old.text {
                // only its place changed
                Fact { subject, mark, ..e.old.clone() }
            } else {
                let day = format!("{:04}-{:02}-{:02}", t.wYear, t.wMonth, t.wDay);
                Fact { subject, mark, day, text, until: e.old.until.clone(), before: None }.correcting(&e.old, &rules)
            };
            let old = e.old.clone();
            if new == old || self.replace(&old, Some(new)) {
                self.memory.editing = None;
            }
            return;
        };
        self.memory.message = Some(Err(wrong));
    }

    fn replace(&mut self, old: &Fact, new: Option<Fact>) -> bool {
        self.memory.deleted = None;
        let done = self.memory.store.replace(old, new);
        let ok = done == Ok(true);
        self.memory.message = (!ok).then(|| Err(done.err().unwrap_or(self.meanwhile())));
        ok
    }

    fn meanwhile(&self) -> String {
        self.say("Luna changed it meanwhile. Look at it again.", "A Luna mudou isso enquanto você olhava. Confira de novo.")
            .into()
    }

    fn put_back(&mut self, fact: Fact) {
        // the choices may have changed since
        if self.rules().allows(&fact) {
            self.memory.message = self.memory.store.change(|facts| facts.push(fact)).err().map(Err);
        }
        self.memory.deleted = None;
    }

    fn choices(&mut self, ui: &mut Ui) {
        ui.heading(self.say("What she may keep", "O que ela pode guardar"));
        ui.add_space(4.0);
        for (i, (kind, _)) in KINDS.iter().enumerate() {
            let key = format!("memory-{kind}");
            let now = self.state.saved_text(&key).to_string();
            let title = |choice: &str| texts::MAY.iter().find(|m| m.0 == choice).map_or("", |m| self.say(m.1, m.2));
            let (mut choice, name) = (now.clone(), self.kind(Some(i)));
            ui.horizontal(|ui| {
                let name = ui.label(name);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let combo = ComboBox::from_id_salt(&key).width(230.0).selected_text(title(&now));
                    let r = combo.show_ui(ui, |ui| {
                        for (choice_, ..) in texts::MAY {
                            ui.selectable_value(&mut choice, choice_.into(), title(choice_));
                        }
                    });
                    r.response.labelled_by(name.id);
                });
            });
            if choice != now {
                let choice = texts::MAY.iter().find(|m| m.0 == choice).unwrap().0;
                if now == "never" && ["password", "document", "bank"].contains(kind) {
                    self.memory.asking = Some(Asking::Open(key, choice));
                } else {
                    self.set(&key, choice.into());
                    if choice == "never" {
                        self.rest(|f| f.is_of(i));
                    }
                }
            }
        }
        let help =
            self.say("What is sensitive she only tells if you ask about it.", "O que é sensível ela só diz se você perguntar.");
        ui.label(RichText::new(help).size(12.5).weak());
        let help = self.say(
            "Numbers of documents and cards are found by their format, and passwords only with a word like \"password\" near them. \
             The other kinds depend on the model getting them right.",
            "Números de documentos e cartões são achados pelo formato, e senhas só com uma palavra como \"senha\" por perto. Os \
             outros tipos dependem de o modelo acertar.",
        );
        ui.label(RichText::new(help).size(12.5).weak());
        ui.add_space(8.0);
        self.blocked(ui);
        ui.add_space(8.0);
        let mut on = self.state.saved_flag("memory-alone");
        if ui.checkbox(&mut on, self.say("Keep what matters by herself", "Guardar sozinha o que importa")).changed() {
            self.set("memory-alone", on.into());
        }
        let help = self.say(
            "When a conversation stops, she looks for what is worth keeping, and shows it in the Luna tab. Off, only what you ask for.",
            "Quando a conversa para, ela vê o que vale guardar e mostra na aba Luna. Desligado, só o que você pedir.",
        );
        ui.label(RichText::new(help).size(12.5).weak());
        ui.add_space(8.0);
        let mut on = self.state.saved_flag("memory-follow-up");
        let text =
            self.say("Also without \"ei luna\", while she still listens", "Também sem \"ei luna\", enquanto ela ainda escuta");
        if ui.checkbox(&mut on, text).changed() {
            self.set("memory-follow-up", on.into());
        }
        let help = self.say("It may keep what the TV says.", "Ela pode guardar o que a TV disser.");
        ui.label(RichText::new(help).size(12.5).weak());
        ui.add_space(8.0);
        let help = self.say(
            "It is all in common text files, in the memory folder beside Luna: any program of your account can read them.",
            "Tudo fica em arquivos de texto comum, na pasta memory, ao lado da Luna: qualquer programa da sua conta consegue ler.",
        );
        ui.label(RichText::new(help).size(12.5).weak());
    }

    fn blocked(&mut self, ui: &mut Ui) {
        ui.label(self.say("Words that you block", "Palavras que você bloqueia"));
        let help = self.say("What has one of them is never kept.", "O que tiver uma delas nunca é guardado.");
        ui.label(RichText::new(help).size(12.5).weak());
        let words: Vec<String> =
            self.state.saved_text("memory-blocked").split('|').filter(|w| !w.is_empty()).map(String::from).collect();
        let mut left = words.clone();
        ui.horizontal_wrapped(|ui| {
            for word in &words {
                let hint = self.say("Stop blocking", "Deixar de bloquear");
                if ui.button(format!("{word}  ×")).on_hover_text(hint).clicked() {
                    left.retain(|w| w != word);
                }
            }
        });
        let mut added = None;
        ui.horizontal(|ui| {
            let hint = self.say("a word or a name", "uma palavra ou um nome");
            let field = ui.add(TextEdit::singleline(&mut self.memory.word).hint_text(hint).desired_width(220.0));
            let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let word = self.memory.word.replace('|', " ").trim().to_string();
            let can = !plain(&word).is_empty() && !words.iter().any(|w| plain(w) == plain(&word));
            if ui.add_enabled(can, Button::new(self.say("Block", "Bloquear"))).clicked() || enter && can {
                left.push(word.clone());
                added = Some(plain(&word));
            }
        });
        if left != words {
            self.set("memory-blocked", left.join("|").into());
        }
        if let Some(word) = added {
            self.memory.word.clear();
            self.rest(|f| format!(" {} ", plain(&f.text)).contains(&format!(" {word} ")));
        }
    }

    /// What is already there does not leave by itself.
    fn rest(&mut self, is: impl Fn(&Fact) -> bool) {
        let rest: Vec<Fact> = self.memory.store.facts().iter().filter(|f| touches(f, &is)).cloned().collect();
        self.memory.asking = (!rest.is_empty()).then_some(Asking::Rest(rest));
    }

    fn ask(&mut self, ctx: &egui::Context) {
        let Some(asking) = &self.memory.asking else { return };
        let (title, yes, no) = match asking {
            Asking::Erase => (
                self.say(
                    "Delete everything that Luna knows about you? This cannot be undone.",
                    "Apagar tudo o que a Luna sabe sobre você? Isso não tem volta.",
                ),
                self.say("Delete everything", "Apagar tudo"),
                self.say("Cancel", "Cancelar"),
            ),
            Asking::Open(..) => (
                self.say(
                    "These will be in a common text file, with no password: any program of your account can read them.",
                    "Isso vai ficar num arquivo de texto comum, sem senha: qualquer programa da sua conta consegue ler.",
                ),
                self.say("Allow", "Liberar"),
                self.say("Cancel", "Cancelar"),
            ),
            Asking::Rest(_) => (
                self.say(
                    "From now on she will not keep this. These are already there. Delete them too?",
                    "Daqui em diante ela não guarda mais isso. Estes já estão na memória. Apagar também?",
                ),
                self.say("Delete them", "Apagar estes"),
                self.say("Leave them", "Deixar"),
            ),
        };
        let mut answer = None;
        let modal = egui::Modal::new(egui::Id::unique("memory")).show(ctx, |ui| {
            ui.set_max_width(440.0);
            ui.label(title);
            if let Asking::Rest(facts) = asking {
                ui.add_space(6.0);
                egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                    for f in facts {
                        let before = f.before.as_ref().map(|b| format!(" ({} \"{}\")", self.say("before:", "antes:"), b.text));
                        ui.label(format!("• {}{}", f.text, before.unwrap_or_default()));
                    }
                });
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.button(yes).clicked() {
                    answer = Some(true);
                }
                if ui.button(no).clicked() {
                    answer = Some(false);
                }
            });
        });
        if answer.is_none() && !modal.should_close() {
            return;
        }
        let asking = self.memory.asking.take().unwrap();
        if answer != Some(true) {
            return;
        }
        (self.memory.deleted, self.memory.editing) = (None, None);
        match asking {
            Asking::Erase => self.memory.message = self.memory.store.change(Vec::clear).err().map(Err),
            Asking::Open(key, choice) => self.set(&key, choice.into()),
            Asking::Rest(gone) => {
                let rules = self.rules();
                let done = self.memory.store.change(|facts| {
                    // of one that was corrected, maybe only what it was before
                    facts.retain(|f| !gone.contains(f) || rules.allows(f));
                    for f in facts.iter_mut().filter(|f| gone.contains(f)) {
                        f.before = None;
                    }
                });
                self.memory.message = done.err().map(Err);
            }
        }
    }

    fn kind(&self, kind: Option<usize>) -> &'static str {
        let (en, pt) = kind.map_or(texts::COMMON, |k| texts::KINDS[k]);
        self.say(en, pt)
    }

    fn day(&self, day: &str) -> String {
        match day.split('-').collect::<Vec<_>>()[..] {
            [y, m, d] if self.lang == Language::Portuguese => format!("{d}/{m}/{y}"),
            _ => day.into(),
        }
    }
}

/// It, or what it was before.
fn touches(fact: &Fact, is: impl Fn(&Fact) -> bool) -> bool {
    is(fact) || fact.before.as_ref().is_some_and(|b| is(b))
}

const _: () = assert!(texts::SUBJECTS.len() == SUBJECTS.len() && texts::KINDS.len() == KINDS.len());
