//! What Luna can do. Each tool has a name and arguments in JSON, and gives what to say.

pub mod apps;
mod clock;
mod confirm;
pub mod day;
pub mod list;
pub mod machine;
mod media;
pub mod memory;
mod notice;
mod reminders;
mod remote;
pub mod spotify;
mod time;
mod volume;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use luna_common::{note, process};
use serde_json::Value;

use crate::llm::Call;
use crate::shortcut::{self, plain};
use apps::App;
use confirm::{Act, Power, Said, Waiting, Yes, how};
use machine::Machine;
use memory::{Memory, Verdict};
use reminders::{Reminders, Which, capital};
use spotify::{Music, Spotify};

pub use clock::NO_SUMS;
pub use confirm::is_question;
pub use time::length;

/// An alarm that nobody stops.
const RINGS: Duration = Duration::from_secs(60);
/// After "ei luna" it makes no sound, and this long is enough for what comes next to be about it.
const CALLED: Duration = Duration::from_secs(20);
/// After this many seconds, what an alarm says is when it was.
const LATE: i64 = 2 * 60;
const MINUTE: i64 = 60;

/// Turning the computer off in some minutes. It is only in memory: after a restart it would turn it off again.
struct Later {
    at: i64,
    how: Power,
    yes: Yes,
    /// The last minute was already told.
    told: bool,
}

#[derive(Default)]
struct Desk {
    reminders: Reminders,
    /// What was asked for, and only the word of the user does.
    waiting: Option<Waiting>,
    later: Option<Later>,
    ringing: Option<Ringing>,
    /// None: the user turned it off.
    memory: Option<Memory>,
    /// What the user said lately, the last one first, and whether that one was with "ei luna".
    said: (Vec<String>, bool),
}

struct Ringing {
    until: Instant,
    sound: bool,
}

pub struct Tools {
    machine: Box<dyn Machine>,
    apps: Mutex<Vec<App>>,
    desk: Mutex<Desk>,
    spotify: Spotify,
    /// Something was just forgotten: the conversation has to forget it too.
    forgot: AtomicBool,
}

/// What was said, when it is an answer to a question of Luna, or to an alarm.
#[derive(Debug, PartialEq)]
pub enum Heard {
    Say(String),
    /// It is another request.
    Other,
}

/// What was kept with nobody asking for it.
#[derive(Debug, Default, PartialEq)]
pub struct Learned {
    /// And whether it corrected another one.
    pub kept: Vec<(String, bool)>,
    /// What the user wants to be asked about.
    pub question: Option<String>,
}

/// What Luna says with nobody asking.
#[derive(Debug, PartialEq)]
pub enum Tick {
    /// And then it rings.
    Alarm(String),
    Say(String),
}

impl Desk {
    /// None if it is off.
    fn memory(&mut self) -> Option<&mut Memory> {
        self.memory.as_mut().filter(|m| m.on())
    }
}

impl Power {
    fn doing(self) -> &'static str {
        match self {
            Power::Off => "Desligando o computador.",
            Power::Restart => "Reiniciando o computador.",
            Power::Sleep => "Suspendendo o computador.",
        }
    }

    /// "Desligo", "desliga".
    fn verb(self, end: &str) -> String {
        let root = match self {
            Power::Off => "deslig",
            Power::Restart => "reinici",
            Power::Sleep => "suspend",
        };
        // "suspendo", but "suspende"
        format!("{root}{}", if self == Power::Sleep && end == "a" { "e" } else { end })
    }
}

impl Tools {
    /// `file`: where the reminders are. None: only in memory.
    pub fn new(machine: impl Machine + 'static, file: Option<PathBuf>, memory: Option<Memory>) -> Tools {
        let desk = Desk { reminders: file.map(Reminders::open).unwrap_or_default(), memory, ..Default::default() };
        Tools {
            machine: Box::new(machine),
            apps: Mutex::default(),
            desk: Mutex::new(desk),
            spotify: Spotify::default(),
            forgot: AtomicBool::new(false),
        }
    }

    /// Reads the Start menu again, and what the model has to know of the tools.
    pub fn list(&self) -> Value {
        match self.machine.apps() {
            Ok(all) => *self.apps.lock().unwrap() = apps::choose(all, self.machine.browser()),
            Err(e) => note!("{} {e}", process::now()),
        }
        let apps = self.apps.lock().unwrap();
        list::all(&apps::told(&apps), self.fresh().memory().is_some())
    }

    /// A whole sentence with a single meaning, which needs no model.
    pub fn find(&self, text: &str) -> Option<Call> {
        shortcut::find(text)
            .or_else(|| shortcut::memory(text).filter(|call| self.has_to_do_with_memory(call)))
            .or_else(|| shortcut::program(text, self.apps.lock().unwrap().iter().map(|a| a.name.as_str())))
    }

    /// "Esquece isso" may be only giving up, if nothing was just kept.
    fn has_to_do_with_memory(&self, (_, args): &Call) -> bool {
        self.fresh().memory().is_some_and(|m| args["which"] != "last" || m.has_last())
    }

    /// Before the first tool of a request: what the one before it asked about is over. `said`: by the user, the last one
    /// first. `called`: with "ei luna", or as the answer to what she had just asked for.
    pub fn begin(&self, said: Vec<String>, called: bool) {
        let mut desk = self.desk.lock().unwrap();
        (desk.waiting, desk.said) = (None, (said, called));
    }

    /// What the model reads of the memory: always, and because of what was said.
    pub fn memory(&self) -> Option<String> {
        self.fresh().memory()?.always()
    }

    /// Whether to look for what to keep in what was said.
    pub fn learns(&self, called: bool) -> bool {
        self.fresh().memory().is_some_and(|m| m.alone(called))
    }

    /// Keeps what the model found in the conversation, by the same rules as what was asked for.
    pub fn learn(&self, calls: &[Call], new: &[String], told: &[String], today: day::Day) -> Result<Learned, String> {
        let mut desk = self.fresh();
        let waits = desk.waiting.as_ref().is_some_and(|w| !w.over());
        let Some(memory) = desk.memory().filter(|m| m.alone(true)) else { return Ok(Learned::default()) };
        let (keep, ask) = memory.learn(calls, new, told, today);
        let mut out = Learned::default();
        for (fact, old) in keep {
            let text = fact.text.clone();
            out.kept.extend(memory.put(fact, &old)?.map(|corrected| (text, corrected)));
        }
        drop(desk);
        // not in the place of another question
        out.question = (!ask.is_empty() && !waits).then(|| self.ask(Act::Keep(ask), to_keep));
        Ok(out)
    }

    pub fn remembers(&self, said: &str) -> Option<String> {
        self.fresh().memory()?.about(said)
    }

    /// With what the window may have changed in the memory, which the conversation no longer agrees with.
    fn fresh(&self) -> MutexGuard<'_, Desk> {
        let mut desk = self.desk.lock().unwrap();
        if desk.memory.as_mut().is_some_and(Memory::refresh) {
            self.forgot.store(true, Relaxed);
        }
        desk
    }

    /// Whether something was forgotten since it was last asked.
    pub fn forgot(&self) -> bool {
        drop(self.fresh());
        self.forgot.swap(false, Relaxed)
    }

    /// Does it, and what to say; or why it failed, for the log.
    pub fn call(&self, (tool, args): &Call) -> Result<String, String> {
        let now = time::now();
        let desk = || self.desk.lock().unwrap();
        match tool.as_str() {
            "datetime" => clock::say(text(args, "what")),
            "volume" => {
                let mixer = args["mixer"] == true;
                self.volume(text(args, "program"), mixer, text(args, "action"), whole(args, "percent"))
            }
            "open_app" => self.open(text(args, "name")),
            "close_app" => self.ask_to_close(text(args, "name")),
            "timer" => {
                let of = |key: &str, unit: i64| whole(args, key).unwrap_or(0).min(1 << 30) as i64 * unit;
                desk().reminders.timer(of("hours", 3600) + of("minutes", MINUTE) + of("seconds", 1), text(args, "label"), now)
            }
            "reminder" => desk().reminders.reminder(text(args, "text"), text(args, "time"), text(args, "day"), now),
            "list_reminders" => Ok(self.reminders(now)),
            "cancel_reminder" => self.cancel(text(args, "which"), now),
            "power" => self.ask_to_turn_off(text(args, "action"), whole(args, "in_minutes").unwrap_or(0)),
            "media" => self.media(text(args, "action")),
            "spotify" => {
                let wish = remote::Wish {
                    action: text(args, "action"),
                    query: text(args, "query"),
                    playlist: text(args, "playlist"),
                    amount: whole(args, "amount"),
                };
                Ok(self.spotify.more(&*self.machine, &wish).unwrap_or_else(|trouble| trouble.say().into()))
            }
            "play_music" => Ok(self.play(&Music {
                query: text(args, "query"),
                kind: text(args, "kind"),
                track: from_end(args, "track"),
                random: args["random"] == true || args["random"] == "true",
            })),
            "remember" => self.remember(args, now),
            "forget" => self.forget(text(args, "which")),
            "recall" => {
                let about = text(args, "about").trim();
                Ok(self.fresh().memory().map_or(NO_MEMORY.into(), |m| if about.is_empty() { m.say() } else { m.recall(about) }))
            }
            _ => Ok("Isso eu ainda não sei fazer.".into()),
        }
    }

    /// The only way into the memory, but for the "pode guardar" that it asks for.
    fn remember(&self, args: &Value, now: i64) -> Result<String, String> {
        let mut desk = self.fresh();
        let (said, called) = desk.said.clone();
        let Some(memory) = desk.memory() else { return Ok(NO_MEMORY.into()) };
        // it may be the TV
        let sure = called || memory.follow_up();
        let old = text(args, "replaces");
        let today = time::local(now).0;
        let (fact, until) = memory::ending(text(args, "fact"), today);
        let until = until.ok().flatten().map(day::Day::iso).unwrap_or_default();
        let fact = memory::as_said(&fact, said.first().map_or("", String::as_str));
        match memory.judge(&fact, text(args, "subject"), text(args, "kind"), &said, today) {
            Verdict::No(why) => Ok(why),
            Verdict::Keep(fact) if sure => memory.keep(memory::Fact { until, ..fact }, old),
            Verdict::Keep(fact) | Verdict::Ask(fact) => {
                drop(desk);
                Ok(self.ask(Act::Keep(vec![(memory::Fact { until, ..fact }, old.into())]), to_keep))
            }
        }
    }

    fn forget(&self, which: &str) -> Result<String, String> {
        let mut desk = self.fresh();
        let Some(memory) = desk.memory() else { return Ok(NO_MEMORY.into()) };
        match memory.find(which) {
            _ if memory.len() == 0 => Ok("A memória já está vazia.".into()),
            memory::Which::None => Ok("Não achei isso na memória.".into()),
            memory::Which::One(i) => {
                let undo = ["last", "isso"].contains(&plain(which).as_str());
                let said = memory.forget(i, undo)?;
                self.forgot.store(true, Relaxed);
                Ok(said)
            }
            memory::Which::Some(some) => Ok(format!("Qual deles? {}", memory.some(&some))),
            memory::Which::All => {
                let n = memory.len();
                drop(desk);
                Ok(self.ask(Act::Erase, |_| match n {
                    1 => "Esqueço a única coisa que guardei sobre você?".into(),
                    n => format!("Esqueço tudo o que guardei, {n} coisas?"),
                }))
            }
        }
    }

    /// The same, for the model: what it looks up is for it to answer with, and not to be said as it is.
    pub fn call_for_model(&self, call: &Call) -> Result<String, String> {
        if call.0 == "datetime" { Ok(clock::look(text(&call.1, "date"))) } else { self.call(call) }
    }

    fn open(&self, said: &str) -> Result<String, String> {
        let apps = self.apps.lock().unwrap();
        let Some(i) = apps::pick(apps.iter().map(|a| a.name.as_str()), said) else {
            return Ok(format!("Não achei o programa \"{}\" no menu Iniciar.", said.trim()));
        };
        self.machine.open(&apps[i], true)?;
        Ok(format!("Abrindo {}.", apps::with_article(&apps[i].name)))
    }

    /// With no program, it is the volume of the computer. `mixer`: the one that Windows gives to Spotify, and not its own.
    fn volume(&self, program: &str, mixer: bool, action: &str, percent: Option<u64>) -> Result<String, String> {
        const ALL: [&str; 9] = ["", "computador", "pc", "sistema", "windows", "geral", "som", "volume", "todos"];
        let said = plain(program);
        if ALL.contains(&said.as_str()) {
            return self.machine.volume(action, percent);
        }
        // it has a volume of its own, on top of the one that Windows gives it
        let wish = match action {
            "set" => "volume",
            "up" => "volume_up",
            "down" => "volume_down",
            _ => "",
        };
        if said == "spotify" && !mixer && !wish.is_empty() && self.machine.access().is_some() {
            let wish = remote::Wish { action: wish, query: "", playlist: "", amount: percent };
            if let Ok(said) = self.spotify.more(&*self.machine, &wish) {
                return Ok(said);
            }
        }
        let sounds = self.machine.sounds()?;
        let found = apps::sounds_of(program, &sounds, &self.machine.windows(), &self.apps.lock().unwrap());
        let Some((name, sounds)) = found else {
            return Ok(format!("Não achei \"{}\" entre os programas com som agora.", program.trim()));
        };
        let name = if mixer { format!("{name} no Windows") } else { name };
        let now = sounds.iter().map(|s| s.volume).max().unwrap_or(0);
        let change = volume::plan(action, percent, now)?;
        self.machine.mix(&sounds, change)?;
        Ok(match change.volume {
            _ if change.muted == Some(true) => format!("{name} sem som."),
            volume => format!("{name} em {}%.", volume.unwrap_or(now)),
        })
    }

    fn media(&self, action: &str) -> Result<String, String> {
        let said = media::control(&*self.machine, action)?;
        let none = [media::NOTHING, media::NO_PLAYER].contains(&said.as_str());
        let away = if none && self.machine.access().is_some() { self.spotify.away(&*self.machine, action).ok() } else { None };
        Ok(away.unwrap_or(said))
    }

    fn play(&self, music: &Music) -> String {
        // it may take a while: nobody waits for the list
        let app = {
            let apps = self.apps.lock().unwrap();
            apps.iter().find(|a| plain(&a.name) == "spotify").cloned()
        };
        self.spotify.play(&*self.machine, app.as_ref(), music).unwrap_or_else(|trouble| trouble.say().into())
    }

    /// Asks about it, together with what the same request already asked about.
    fn ask(&self, act: Act, question: impl Fn(&Act) -> String) -> String {
        let mut desk = self.desk.lock().unwrap();
        let act = match (desk.waiting.take().filter(|w| !w.over()).map(|w| w.act), act) {
            (None, act) => act,
            (Some(Act::Close(Some(mut names))), Act::Close(Some(more))) => {
                names.extend(more.into_iter().filter(|m| !names.contains(m)).collect::<Vec<_>>());
                Act::Close(Some(names))
            }
            (Some(Act::Keep(mut facts)), Act::Keep(more)) => {
                facts.extend(more);
                Act::Keep(facts)
            }
            (Some(old), act) if old.word() == act.word() => act,
            (Some(old), act) => {
                desk.waiting = Some(Waiting::new(old));
                return format!("Uma coisa de cada vez: depois me peça de novo para {}.", act.word());
            }
        };
        let text = format!("{} {}", question(&act), how(&act));
        desk.waiting = Some(Waiting::new(act));
        text
    }

    fn ask_to_close(&self, said: &str) -> Result<String, String> {
        let windows = self.machine.windows();
        let apps = self.apps.lock().unwrap();
        let all = ["tudo", "todos", "todos os programas"].contains(&plain(said).as_str());
        if windows.is_empty() {
            return Ok("Não há nenhum programa aberto.".into());
        }
        let act = if all {
            Act::Close(None)
        } else {
            let Some((name, _)) = apps::windows_of(said, &windows, &apps) else {
                return Ok(format!("Não achei nenhuma janela aberta de \"{}\".", said.trim()));
            };
            Act::Close(Some(vec![name]))
        };
        let open = apps::open_now(&windows, &apps);
        Ok(self.ask(act, |act| match act {
            Act::Close(Some(names)) => format!("Fecho {}?", apps::together(names)),
            _ if open.len() <= 4 => format!("Fecho {}?", apps::together(&open)),
            _ => format!("Fecho os {} programas abertos?", open.len()),
        }))
    }

    fn ask_to_turn_off(&self, action: &str, minutes: u64) -> Result<String, String> {
        let how = match action {
            "off" => Power::Off,
            "restart" => Power::Restart,
            "sleep" => Power::Sleep,
            _ => return Err(format!("no {action:?}")),
        };
        let minutes = minutes.min(24 * 60) as i64;
        let when = if minutes > 0 { format!(" daqui a {}", time::spell(minutes * MINUTE)) } else { String::new() };
        Ok(self.ask(Act::Power(how, minutes), |_| format!("{} o computador{when}?", capital(&how.verb("o")))))
    }

    /// All that cannot be undone starts here, and only the word of the user makes a `Yes`.
    fn carry_out(&self, act: Act, yes: Yes) -> Result<String, String> {
        match act {
            Act::Close(names) => Ok(self.close(names, &yes)),
            Act::Power(how, 0) => self.machine.power(how, &yes).map(|_| how.doing().into()),
            Act::Power(how, minutes) => {
                let seconds = minutes * MINUTE;
                self.desk.lock().unwrap().later = Some(Later { at: time::now() + seconds, how, yes, told: minutes < 2 });
                let stop = "Para desistir, diga \"cancela o desligamento\".";
                Ok(format!("Combinado, {} o computador daqui a {}. {stop}", how.verb("o"), time::spell(seconds)))
            }
            Act::Forget => {
                let mut desk = self.desk.lock().unwrap();
                desk.later = None;
                desk.reminders.clear().map(|_| "Apaguei todos os lembretes e timers.".into())
            }
            Act::Keep(facts) => {
                let mut desk = self.fresh();
                let Some(memory) = desk.memory() else { return Ok(NO_MEMORY.into()) };
                let said = facts.into_iter().map(|(fact, old)| memory.keep(fact, &old));
                said.collect::<Result<Vec<_>, _>>().map(|all| all.join(" "))
            }
            Act::Erase => {
                if let Some(memory) = self.fresh().memory() {
                    memory.clear()?;
                }
                self.forgot.store(true, Relaxed);
                Ok("Esqueci tudo o que tinha guardado sobre você.".into())
            }
        }
    }

    fn close(&self, names: Option<Vec<String>>, yes: &Yes) -> String {
        let apps = self.apps.lock().unwrap();
        let of = |windows: Vec<apps::Window>| match &names {
            None => windows,
            Some(names) => names.iter().filter_map(|n| apps::windows_of(n, &windows, &apps)).flat_map(|(_, w)| w).collect(),
        };
        // as they are now: some may have closed while it was asked
        let windows = of(self.machine.windows());
        if windows.is_empty() {
            return "Já estava fechado.".into();
        }
        let closed = self.machine.close(&windows, yes);
        let left: Vec<apps::Window> = of(self.machine.windows()).into_iter().filter(|w| windows.contains(w)).collect();
        let left = apps::open_now(&left, &apps);
        match &names {
            _ if closed < windows.len() && !left.is_empty() => {
                format!(
                    "Pedi para fechar, mas ainda não {}: {}. Veja se há alguma pergunta na tela.",
                    if left.len() == 1 { "fechou" } else { "fecharam" },
                    apps::together(&left)
                )
            }
            None => "Fechei tudo.".into(),
            Some(_) => format!("Fechei {}.", apps::together(&apps::open_now(&windows, &apps))),
        }
    }

    fn reminders(&self, now: i64) -> String {
        let desk = self.desk.lock().unwrap();
        let later = desk
            .later
            .as_ref()
            .map(|l| format!("O computador {} daqui a {}.", l.how.verb("a"), time::spell((l.at - now).max(1))));
        match later {
            Some(later) if desk.reminders.len() == 0 => later,
            Some(later) => format!("{} {later}", desk.reminders.say(now)),
            None => desk.reminders.say(now),
        }
    }

    fn cancel(&self, which: &str, now: i64) -> Result<String, String> {
        let said = plain(which);
        let about = |words: &[&str]| words.iter().any(|w| said.contains(w));
        if (said.is_empty() || about(&["timer", "alarme"])) && self.quiet() {
            return Ok("Pronto, parei o alarme.".into());
        }
        let mut desk = self.desk.lock().unwrap();
        let found = desk.reminders.find(which);
        let none = desk.reminders.len() == 0;
        if (none || about(&["computador", "desligamento"]) || about(&["deslig", "reinici", "suspen"]) && found == Which::None)
            && let Some(l) = desk.later.take()
        {
            return Ok(format!("Cancelado: não vou mais {} o computador.", Act::Power(l.how, 0).word()));
        }
        match found {
            _ if none => Ok("Não há nenhum lembrete nem timer.".into()),
            Which::One(i) => desk.reminders.cancel(i, now),
            Which::Some(some) => Ok(format!("Qual deles? {}", desk.reminders.some(&some, now))),
            Which::None => Ok(format!("Não achei esse. {}", desk.reminders.say(now))),
            Which::All => {
                let n = desk.reminders.len();
                drop(desk);
                Ok(self.ask(Act::Forget, |_| format!("Apago os {n} lembretes e timers?")))
            }
        }
    }

    /// An answer to what was asked, or to the alarm. `unsure`: the text may be wrong. `follow_up`: with no "ei luna".
    pub fn hear(&self, text: &str, unsure: bool, follow_up: bool) -> Heard {
        let mut desk = self.desk.lock().unwrap();
        desk.waiting = desk.waiting.take().filter(|w| !w.over());
        if let Some(w) = &desk.waiting {
            match w.hear(text) {
                Said::Yes(yes) if !unsure => {
                    let act = desk.waiting.take().unwrap().act;
                    drop(desk);
                    let tool = match act {
                        Act::Close(_) => "close_app",
                        Act::Power(..) => "power",
                        Act::Forget => "cancel_reminder",
                        Act::Keep(_) => "remember",
                        Act::Erase => "forget",
                    };
                    return Heard::Say(self.carry_out(act, yes).unwrap_or_else(|e| {
                        note!("{} {tool} failed: {e}", process::now());
                        failed(tool).into()
                    }));
                }
                Said::Yes(_) | Said::Almost => return Heard::Say(how(&w.act)),
                Said::No => {
                    let act = desk.waiting.take().unwrap().act;
                    if desk.ringing.take().is_some() {
                        self.machine.ring(false);
                    }
                    return Heard::Say(format!("Tá bom, não vou {}.", act.word()));
                }
                Said::Other => {}
            }
        }
        drop(desk);
        // an "ok" that was not clear may be of the TV
        if !(unsure && follow_up) && shortcut::stops(text) && self.quiet() {
            return Heard::Say("Pronto, parei.".into());
        }
        Heard::Other
    }

    /// Whether there is an alarm that nobody stopped, and whether it still has a sound.
    pub fn ringing(&self) -> (bool, bool) {
        let desk = self.desk.lock().unwrap();
        (desk.ringing.is_some(), desk.ringing.as_ref().is_some_and(|r| r.sound))
    }

    /// Stops the alarm. False if there was none.
    pub fn quiet(&self) -> bool {
        let rang = self.desk.lock().unwrap().ringing.take().is_some();
        if rang {
            self.machine.ring(false);
        }
        rang
    }

    /// Somebody said "ei luna": the alarm would be louder than what comes next.
    pub fn called(&self) {
        if let Some(ringing) = self.desk.lock().unwrap().ringing.as_mut().filter(|r| r.sound) {
            *ringing = Ringing { until: Instant::now() + CALLED, sound: false };
            self.machine.ring(false);
        }
    }

    /// To be asked all the time.
    pub fn tick(&self, now: i64) -> Option<Tick> {
        let mut desk = self.desk.lock().unwrap();
        let due = desk.reminders.due(now);
        if !due.is_empty() {
            let late = |at: i64| now - at > LATE;
            let text = due.iter().map(|r| r.alarm(late(r.at), now)).collect::<Vec<_>>().join(" ");
            let rings = due.iter().any(|r| !late(r.at));
            if rings {
                desk.ringing = Some(Ringing { until: Instant::now() + RINGS, sound: true });
                self.machine.ring(true);
            }
            self.machine.notify(&text);
            return Some(if rings { Tick::Alarm(text) } else { Tick::Say(text) });
        }
        if desk.ringing.as_ref().is_some_and(|r| Instant::now() > r.until) {
            desk.ringing = None;
            self.machine.ring(false);
        }
        let later = desk.later.as_mut()?;
        let text = if now - later.at > LATE {
            // the computer was asleep, and whoever woke it up wants to use it
            desk.later = None;
            "A hora de desligar o computador já passou, então não vou mais fazer isso.".into()
        } else if now >= later.at {
            let l = desk.later.take()?;
            match self.machine.power(l.how, &l.yes) {
                Ok(()) => l.how.doing().into(),
                Err(e) => {
                    note!("{} power failed: {e}", process::now());
                    failed("power").into()
                }
            }
        } else if later.at - now <= MINUTE && !later.told {
            later.told = true;
            format!("O computador {} em 1 minuto. Para desistir, diga \"cancela o desligamento\".", later.how.verb("a"))
        } else {
            return None;
        };
        self.machine.notify(&text);
        Some(Tick::Say(text))
    }

    pub fn now() -> i64 {
        time::now()
    }
}

/// What came out of a tool, with nothing of what is only for the model.
pub fn plain_result(result: &str) -> String {
    let result = result.split(NO_SUMS).next().unwrap_or_default();
    let result = result.split(clock::AGAIN).next().unwrap_or_default().trim();
    capital(result) + if result.ends_with(['.', '?', '!']) { "" } else { "." }
}

/// What the model may read of what came out of a tool, then and later. The names of what plays are for the user only:
/// Spotify does not let what is theirs go to a model. Only the sentences that are known to have none of it pass.
pub fn kept<'a>(tool: &str, result: &'a str) -> &'a str {
    match tool {
        "media" | "play_music" if media::SAYS.contains(&result) || spotify::is_ours(result) => result,
        // or it would say that it did not skip
        "play_music" if result.starts_with(spotify::ANOTHER) => "Pulei para outra do mesmo artista.",
        // or it would say that it never said them
        "play_music" if result.starts_with(spotify::TRACK) => {
            "Tocando a faixa que foi pedida. Eu disse o número e o nome dela, mas não posso guardar: se o usuário lembrar \
             qual era, está certo."
        }
        "play_music" => "Tocando o que foi pedido.",
        "media" => "Falei o nome da música, mas não guardo esse nome.",
        "spotify" => remote::read(result),
        // or it would still know it
        "forget" if result.starts_with(memory::FORGOT) => "Esqueci o que foi pedido.",
        _ => result,
    }
}

/// Whether the model has something to do with what came out: to say it, or to use another tool.
pub fn goes_on(tool: &str) -> bool {
    ["datetime", "list_reminders", "cancel_reminder", "recall"].contains(&tool)
}

fn text<'a>(args: &'a Value, key: &str) -> &'a str {
    args[key].as_str().unwrap_or_default()
}

/// A model may write 30, 30.0, "30" or "30%".
/// As `whole`, but -1 is the last one, and 0 none.
fn from_end(args: &Value, key: &str) -> i64 {
    args[key].as_f64().or_else(|| args[key].as_str()?.trim().parse().ok()).unwrap_or(0.0).round() as i64
}

fn whole(args: &Value, key: &str) -> Option<u64> {
    let v = &args[key];
    let n = v.as_f64().or_else(|| v.as_str()?.trim().trim_end_matches('%').trim_end().parse().ok())?;
    (n >= 0.0).then_some(n.round() as u64)
}

/// What it asks about before keeping it.
fn to_keep(act: &Act) -> String {
    let Act::Keep(facts) = act else { return String::new() };
    let facts: Vec<String> = facts.iter().map(|f| format!("\"{}\"", f.0.text)).collect();
    format!("Guardo {}?", facts.join(" e "))
}

const NO_MEMORY: &str = "A minha memória está desligada nas configurações.";

/// What works, for "o que você sabe fazer?".
pub const ABOUT: &str = "Digo a hora e a data, mudo o volume, abro e fecho programas, controlo a música, cuido de lembretes e \
                         timers, guardo o que você me pedir com \"lembra que\", desligo o computador e converso com você. Com o Spotify conectado, também toco pelo nome e cuido da \
                         fila, das curtidas e das playlists.";

/// What to say when the tool did not work.
pub fn failed(tool: &str) -> &'static str {
    match tool {
        "volume" => "Não consegui mudar o volume.",
        "open_app" => "Não consegui abrir o programa.",
        "timer" | "reminder" => "Não consegui guardar isso, então não vou avisar.",
        "remember" => "Não consegui guardar isso na memória.",
        "forget" => "Não consegui apagar isso da memória.",
        "power" => "Não consegui desligar o computador.",
        "media" => "Não consegui controlar a música.",
        _ => "Não consegui fazer isso.",
    }
}

#[cfg(test)]
pub mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use luna_common::vault::{Access, SCOPES};

    use super::apps::{Sound, Window};
    use super::media::{Key, Player};
    use luna_common::settings;

    use super::memory::Rules;
    use super::*;
    use crate::web::{Answer, Ask};

    /// What the internet answers: the start of the path, the status and the body. Each of them once, but for the last.
    type Page = (&'static str, u16, String);

    /// A computer that does nothing, and what it was asked to.
    #[derive(Clone, Default)]
    pub struct Fake {
        pub did: Arc<Mutex<Vec<String>>>,
        windows: Arc<Mutex<Vec<Window>>>,
        sounds: Arc<Mutex<Vec<Sound>>>,
        /// A program that asks whether to save.
        stays: Option<isize>,
        pub players: Arc<Mutex<Vec<Player>>>,
        pub access: Arc<Mutex<Option<Access>>>,
        pub web: Arc<Mutex<Vec<Page>>>,
        /// What was sent to it.
        pub sent: Arc<Mutex<Vec<(String, String)>>>,
    }

    impl Fake {
        fn note(&self, what: String) {
            self.did.lock().unwrap().push(what);
        }

        pub fn play(&self, title: &str, artist: &str) {
            self.players.lock().unwrap().push(player("Spotify.exe", true, title, artist));
        }

        fn taken(&self) -> Vec<String> {
            std::mem::take(&mut self.did.lock().unwrap())
        }
    }

    impl Machine for Fake {
        fn volume(&self, action: &str, percent: Option<u64>) -> Result<String, String> {
            self.note(format!("volume {action} {percent:?}"));
            Ok("Volume em 30%.".into())
        }
        fn sounds(&self) -> Result<Vec<Sound>, String> {
            Ok(self.sounds.lock().unwrap().clone())
        }
        fn mix(&self, sounds: &[Sound], change: volume::Change) -> Result<(), String> {
            let pids: Vec<u32> = sounds.iter().map(|s| s.pid).collect();
            self.note(format!("mix {pids:?} {:?} {:?}", change.volume, change.muted));
            Ok(())
        }
        fn apps(&self) -> Result<Vec<App>, String> {
            let app = |name: &str| App { name: name.into(), id: name.to_lowercase(), file: String::new() };
            Ok(["Word", "Excel", "Google Chrome", "Calculadora"].map(app).into())
        }
        fn open(&self, app: &App, front: bool) -> Result<(), String> {
            self.note(format!("open {}{}", app.name, if front { "" } else { " behind" }));
            Ok(())
        }
        fn browser(&self) -> String {
            "google chrome".into()
        }
        fn windows(&self) -> Vec<Window> {
            self.windows.lock().unwrap().clone()
        }
        fn close(&self, windows: &[Window], _: &Yes) -> usize {
            windows.iter().for_each(|w| self.note(format!("close {}", w.title)));
            let mut all = self.windows.lock().unwrap();
            let before = all.len();
            all.retain(|w| !windows.contains(w) || Some(w.handle) == self.stays);
            before - all.len()
        }
        fn power(&self, how: Power, _: &Yes) -> Result<(), String> {
            self.note(format!("power {how:?}"));
            Ok(())
        }
        fn notify(&self, _: &str) {
            self.note("notify".into());
        }
        fn ring(&self, on: bool) {
            self.note(format!("ring {on}"));
        }
        fn players(&self) -> Result<Vec<Player>, String> {
            Ok(self.players.lock().unwrap().clone())
        }
        fn press(&self, player: &str, key: Key) -> Result<bool, String> {
            self.note(format!("{key:?} {player}"));
            Ok(player != "stubborn")
        }
        fn access(&self) -> Option<Access> {
            self.access.lock().unwrap().clone()
        }
        fn keep(&self, access: &Access) -> Result<(), String> {
            *self.access.lock().unwrap() = Some(access.clone());
            Ok(())
        }
        fn web(&self, ask: &Ask) -> Result<Answer, String> {
            let path = ask.url.split_once(".com").unwrap().1;
            self.sent.lock().unwrap().push((format!("{} {path}", ask.method), ask.body.map_or("", |b| b.1).into()));
            let mut all = self.web.lock().unwrap();
            let is = |w: &Page| path.starts_with(w.0);
            let i = all.iter().position(is).ok_or("offline")?;
            let (_, status, body) = if all.iter().filter(|w| is(w)).count() > 1 { all.remove(i) } else { all[i].clone() };
            Ok(Answer { status, body })
        }
    }

    /// What the model would ask for, after somebody said `said`.
    fn remember(tools: &Tools, said: &str, called: bool, fact: &str, kind: &str) -> String {
        tools.begin(vec![said.into()], called);
        let args = json!({"fact": fact, "subject": "user", "kind": kind});
        tools.call(&("remember".into(), args)).unwrap()
    }

    #[test]
    fn the_memory_by_voice() {
        let (tools, _) = with(&[]);
        let find = |text: &str| tools.find(text).map(|c| tools.call(&c).unwrap());
        assert!(find("O que você sabe sobre mim?").unwrap().starts_with("Ainda não guardei nada"));
        assert_eq!((find("Esquece isso."), find("Esquece tudo.")), (None, Some("A memória já está vazia.".into())));
        let said = "Lembra que a minha irmã se chama Clara Inventada.";
        // with no "ei luna", only with a "pode guardar"
        assert_eq!(
            remember(&tools, said, false, "Minha irmã se chama Clara Inventada", "others"),
            "Guardo \"Minha irmã se chama Clara Inventada\"? Para confirmar, diga \"pode guardar\"."
        );
        assert_eq!(tools.memory(), None);
        assert_eq!(
            remember(&tools, said, true, "Minha irmã se chama Clara Inventada", "others"),
            "Guardei: \"Minha irmã se chama Clara Inventada\"."
        );
        assert_eq!(
            tools.remembers("Como é o nome da minha irmã?").as_deref(),
            Some("memória: Minha irmã se chama Clara Inventada")
        );
        assert!(!tools.forgot());
        assert_eq!(find("Esquece isso.").as_deref(), Some("Esqueci: \"Minha irmã se chama Clara Inventada\"."));
        assert!(tools.forgot() && !tools.forgot() && tools.memory().is_none());

        // all of it, only with its own word
        remember(&tools, "Lembra que eu gosto de samba.", true, "Gosto de samba", "none");
        remember(&tools, "Lembra que eu gosto de café.", true, "Gosto de café", "none");
        assert_eq!(
            find("Esquece tudo.").as_deref(),
            Some("Esqueço tudo o que guardei, 2 coisas? Para confirmar, diga \"pode esquecer\".")
        );
        assert_eq!(tools.hear("Sim.", false, true), Heard::Say("Para confirmar, diga \"pode esquecer\".".into()));
        assert_eq!(tools.hear("Pode esquecer.", true, true), Heard::Say("Para confirmar, diga \"pode esquecer\".".into()));
        assert!(tools.memory().is_some());
        assert_eq!(
            tools.hear("Pode esquecer.", false, true),
            Heard::Say("Esqueci tudo o que tinha guardado sobre você.".into())
        );
        assert!(tools.forgot() && tools.memory().is_none());
    }

    /// With each choice of the settings, by each way into the memory: what is "never" does not reach the disk.
    #[test]
    fn never_is_never() {
        let folder = std::env::temp_dir().join(format!("luna_never_{}", std::process::id()));
        for (choice, kept) in [("never", false), ("ask", true), ("mark", true), ("keep", true)] {
            let saved = json!({"memory-password": choice, "memory-follow-up": true});
            let memory = Memory::open(Some(folder.clone()), Rules::read(saved.as_object().unwrap()));
            let tools = Tools::new(Fake::default(), None, Some(memory));
            let said = "Lembra que a minha senha é girassol azul.";
            for (called, fact, kind) in [
                (true, "Minha senha é girassol azul", "password"),
                (true, "Girassol azul", "none"),
                (false, "Girassol azul", ""),
            ] {
                remember(&tools, said, called, fact, kind);
                tools.hear("Pode guardar.", false, false);
            }
            let files =
                std::fs::read_dir(&folder).map(|d| d.flatten().map(|f| std::fs::read_to_string(f.path()).unwrap()).collect());
            let text: String = files.unwrap_or_default();
            assert_eq!(text.to_lowercase().contains("girassol"), kept, "{choice}: {text}");
            let _ = std::fs::remove_dir_all(&folder);
        }
        // what was asked before the user changed it is not kept after
        let file = std::env::temp_dir().join(format!("luna_never_{}.json", std::process::id()));
        let set = |saved: Value| settings::write(&file, &saved.to_string()).unwrap();
        set(json!({"memory-password": "ask"}));
        let memory = Memory::open(Some(folder.clone()), Rules::read(&Default::default())).watching(file.clone());
        let tools = Tools::new(Fake::default(), None, Some(memory));
        let ask = || remember(&tools, "", true, "Minha senha é girassol azul", "password");
        assert!(ask().starts_with("Guardo "));
        set(json!({"memory-password": "never", "memory-blocked": "girafa"}));
        assert_eq!(tools.hear("Pode guardar.", false, false), say("Não guardei: as configurações da memória não deixam mais."));
        assert!(ask().contains("\"nunca\"") && remember(&tools, "", true, "Gosto de girafa", "").contains("bloqueou"));
        set(json!({"memory": false}));
        assert_eq!(remember(&tools, "", true, "Gosto de samba", ""), NO_MEMORY);
        assert!(tools.find("Esquece tudo.").is_none() && tools.memory().is_none() && !folder.exists());
        std::fs::remove_file(file).unwrap();
        let off = Tools::new(Fake::default(), None, None);
        assert_eq!(remember(&off, "", true, "Gosto de samba", "none"), NO_MEMORY);
        assert!(off.find("Esquece tudo.").is_none() && !off.list().to_string().contains("remember"));
    }

    /// With these programs open.
    pub fn with(names: &[&str]) -> (Tools, Fake) {
        let window = |(i, name): (usize, &&str)| Window {
            handle: i as isize,
            title: name.to_string(),
            id: name.to_lowercase(),
            ..Default::default()
        };
        let windows = names.iter().enumerate().map(window).collect();
        let fake = Fake { windows: Arc::new(Mutex::new(windows)), ..Default::default() };
        let tools = Tools::new(fake.clone(), None, Some(Memory::open(None, Rules::read(&Default::default()))));
        tools.list();
        (tools, fake)
    }

    fn call(tools: &Tools, tool: &str, args: Value) -> String {
        tools.call(&(tool.into(), args)).unwrap()
    }

    fn say(text: &str) -> Heard {
        Heard::Say(text.into())
    }

    #[test]
    fn the_volume_of_a_program() {
        let (tools, fake) = with(&[]);
        let sound = |pid, file: &str, volume| Sound { pid, file: file.into(), volume, ..Default::default() };
        let app = |name: &str, file: &str| App { name: name.into(), file: file.into(), ..Default::default() };
        *tools.apps.lock().unwrap() = vec![
            app("Lagoa", r"C:\Lagoa\lagoa.exe"),
            app("Papo", r"C:\Papo\Update.exe"),
            app("Google Chrome", r"C:\G\chrome.exe"),
        ];
        *fake.windows.lock().unwrap() = vec![Window {
            handle: 1,
            title: "Vale do Vento".into(),
            file: r"C:\Lagoa\jogos\vv-win64.exe".into(),
            id: "".into(),
        }];
        *fake.sounds.lock().unwrap() = vec![
            sound(1, r"C:\Lagoa\bin\lagoawebhelper.exe", 100),
            sound(2, r"C:\Lagoa\jogos\vv-win64.exe", 50),
            sound(3, r"C:\Papo\app-1\Papo.exe", 40),
            sound(4, r"C:\Papo\app-1\Papo.exe", 40),
        ];
        for (program, action, percent, said, did) in [
            ("Lagoa", "down", Some(80), "Lagoa em 20%.", "mix [1] Some(20) None"),
            ("vale do vento", "down", Some(80), "Vale do Vento em 10%.", "mix [2] Some(10) None"),
            ("Papo", "set", Some(80), "Papo em 80%.", "mix [3, 4] Some(80) Some(false)"),
            ("Papo", "up", None, "Papo em 50%.", "mix [3, 4] Some(50) Some(false)"),
            ("Papo", "mute", None, "Papo sem som.", "mix [3, 4] None Some(true)"),
            ("Papo", "unmute", None, "Papo em 40%.", "mix [3, 4] None Some(false)"),
            ("Chrome", "mute", None, "Não achei \"Chrome\" entre os programas com som agora.", ""),
            ("", "down", Some(80), "Volume em 30%.", "volume down Some(80)"),
            ("computador", "mute", None, "Volume em 30%.", "volume mute None"),
        ] {
            let args = json!({"program": program, "action": action, "percent": percent});
            assert_eq!(call(&tools, "volume", args), said);
            assert_eq!(fake.taken().join(" "), did, "{program} {action}");
        }
    }

    #[test]
    fn an_album_in_the_queue() {
        let songs = json!({"items": [{"name": "A", "uri": "track:1"}, {"name": "B", "uri": "track:2"}, {"name": "C", "uri": "track:3"}]});
        let pages = |queue: &[u16]| {
            let mut all = vec![("/v1/search", 200, results()), ("/v1/albums/", 200, songs.clone())];
            all.extend(queue.iter().map(|status| ("/v1/me/player/queue", *status, json!(null))));
            all
        };
        let args = json!({"action": "queue_album", "query": "Rio Claro"});
        let (tools, fake) = connected(&pages(&[204]));
        let said = call(&tools, "spotify", args.clone());
        assert_eq!(said, "Pus na fila o álbum Rio Claro ZZ, de Gal Inventada ZZ.");
        assert!(!kept("spotify", &said).contains("ZZ"));
        let sent: Vec<String> =
            fake.sent.lock().unwrap().iter().map(|s| s.0.clone()).filter(|s| s.starts_with("POST /v1")).collect();
        assert_eq!(sent, ["1", "2", "3"].map(|n| format!("POST /v1/me/player/queue?uri=track%3A{n}")));

        let said = call(&connected(&pages(&[204, 500])).0, "spotify", args.clone());
        assert_eq!(said, "Só consegui pôr na fila 1 das 3 músicas do álbum Rio Claro ZZ, de Gal Inventada ZZ.");
        assert!(!kept("spotify", &said).contains("ZZ"));
        let said = call(&connected(&pages(&[404])).0, "spotify", args);
        assert!(spotify::is_ours(&said), "{said}");
        let said = call(&tools, "spotify", json!({"action": "clear_queue"}));
        assert!(said.contains("não me deixa") && kept("spotify", &said) == said);
    }

    #[test]
    fn songs_that_nobody_named_in_the_queue() {
        let song = |i: u32| json!({"name": format!("Vento {i}"), "uri": format!("track:{i}"), "artists": [{"name": "Gal ZZ"}]});
        let page = |artists: Value| {
            connected(&[
                ("/v1/me/top/artists", 200, artists),
                ("/v1/artists/", 200, json!({"items": [{"uri": "album:1"}]})),
                ("/v1/albums/", 200, json!({"items": (1..=9).map(song).collect::<Vec<_>>()})),
                ("/v1/me/player/queue", 204, json!(null)),
            ])
            .0
        };
        let tools = page(json!({"items": [{"uri": "artist:1"}, {"uri": "artist:2"}]}));
        let one = call(&tools, "spotify", json!({"action": "queue_for_me"}));
        assert!(one.starts_with("Pus na fila: Vento ") && one.ends_with(", de Gal ZZ."), "{one}");
        assert_eq!(kept("spotify", &one), "Pus na fila.");
        let some = call(&tools, "spotify", json!({"action": "queue_for_me", "amount": 3}));
        assert!(some.ends_with("músicas na fila, de artistas que você ouve."), "{some}");
        let none = call(&page(json!({"items": []})), "spotify", json!({"action": "queue_for_me"}));
        assert!(spotify::is_ours(&none), "{none}");
    }

    #[test]
    fn songs_of_a_style_and_no_playlist() {
        let song = |i: u32| json!({"name": format!("Vento {i}"), "uri": format!("track:{i}"), "artists": [{"name": "Gal ZZ"}]});
        let found = |many: u32| json!({"tracks": {"total": many, "items": (1..=many).map(song).collect::<Vec<_>>()}});
        let page = |all: &[u32]| {
            let mut pages: Vec<_> = all.iter().map(|n| ("/v1/search", 200, found(*n))).collect();
            pages.push(("/v1/me/player/devices", 200, here()));
            pages.push(("/v1/me/player/play", 204, json!(null)));
            pages.push(("/v1/me/player/queue", 204, json!(null)));
            connected(&pages)
        };
        let play = |tools: &Tools, query: &str| call(tools, "play_music", json!({"query": query, "kind": "style"}));
        let asked = |fake: &Fake, what: &str| fake.sent.lock().unwrap().iter().filter(|s| s.0.contains(what)).count();

        let (tools, fake) = page(&[9]);
        let said: std::collections::HashSet<_> = (0..12).map(|_| play(&tools, "forró")).collect();
        assert!(
            said.len() > 1 && said.iter().all(|s| s.starts_with("Tocando Vento ") && s.ends_with(", de Gal ZZ.")),
            "{said:?}"
        );
        assert!(asked(&fake, "genre%3A") == 12 * 5 && asked(&fake, "playlist") == 0);
        assert!(!fake.sent.lock().unwrap().iter().any(|s| s.1.contains("context_uri")));

        // "forró antigo", "forro antigo", and then "forró"
        let (tools, fake) = page(&[0, 0, 9]);
        assert!(play(&tools, "forró antigo").starts_with("Tocando Vento "));
        // and four more pages of the last one
        assert_eq!(asked(&fake, "genre%3A"), 3 + 4);
        assert!(play(&page(&[0]).0, "forró").contains("Se quiser uma playlist, é só pedir."));

        let (tools, fake) = page(&[9]);
        let queue =
            |amount: Value| call(&tools, "spotify", json!({"action": "queue_style", "query": "forró", "amount": amount}));
        let one = queue(json!(null));
        assert!(one.starts_with("Pus na fila: Vento ") && asked(&fake, "/queue") == 1, "{one}");
        assert_eq!(queue(json!(4)), "Pus 4 músicas desse gênero na fila.");
        assert_eq!(asked(&fake, "/queue"), 5);
        assert_eq!(call(&tools, "spotify", json!({"action": "queue_style"})), "Não achei isso no Spotify.");
    }

    #[test]
    fn a_song_of_anybody_now() {
        let song = |i: u32| json!({"name": format!("Vento {i}"), "uri": format!("track:{i}"), "artists": [{"name": "Gal ZZ"}]});
        let songs: Vec<Value> = (1..=9).map(song).collect();
        let liked: Vec<Value> = (1..=40).map(|i| json!({"track": song(i)})).collect();
        let (tools, fake) = connected(&[
            ("/v1/search", 200, json!({"tracks": {"items": songs}})),
            ("/v1/me/top/artists", 200, json!({"items": [{"uri": "artist:1"}]})),
            ("/v1/me/tracks", 200, json!({"items": liked})),
            ("/v1/artists/", 200, json!({"items": [{"uri": "album:1"}]})),
            ("/v1/albums/", 200, json!({"items": songs})),
            ("/v1/me/player/devices", 200, here()),
            ("/v1/me/player/play", 204, json!(null)),
        ]);
        let played = |args: Value| {
            let said = call(&tools, "play_music", args);
            let body: Value = serde_json::from_str(&fake.sent.lock().unwrap().last().unwrap().1).unwrap();
            let uris: Vec<String> = body["uris"].as_array().unwrap().iter().map(|u| u.as_str().unwrap().into()).collect();
            (said, uris)
        };
        for (kind, many) in [("any", 9), ("for_me", 1)] {
            let (said, uris) = played(json!({"query": "", "kind": kind}));
            // what it says is what comes first
            assert_eq!(said, format!("Tocando Vento {}, de Gal ZZ.", uris[0].trim_start_matches("track:")));
            assert!(uris.len() == many && kept("play_music", &said) == "Tocando o que foi pedido.");
        }
        let (_, inorder) = played(json!({"query": "", "kind": "liked"}));
        let (said, mut mixed) = played(json!({"query": "", "kind": "liked", "random": true}));
        assert_eq!(said, format!("Tocando Vento {}, de Gal ZZ, das suas curtidas.", mixed[0].trim_start_matches("track:")));
        assert_ne!(inorder, mixed);
        mixed.sort_by_key(|u| u[6..].parse::<u32>().unwrap());
        assert_eq!(inorder, mixed);
    }

    #[test]
    fn each_song_of_another_artist() {
        const NAMES: [&str; 12] = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"];
        // "artist:c" has "album:c", which has "track:c"
        const ALBUMS: [&str; 12] = [
            "/v1/artists/a/",
            "/v1/artists/b/",
            "/v1/artists/c/",
            "/v1/artists/d/",
            "/v1/artists/e/",
            "/v1/artists/f/",
            "/v1/artists/g/",
            "/v1/artists/h/",
            "/v1/artists/i/",
            "/v1/artists/j/",
            "/v1/artists/k/",
            "/v1/artists/l/",
        ];
        const SONGS: [&str; 12] = [
            "/v1/albums/a/",
            "/v1/albums/b/",
            "/v1/albums/c/",
            "/v1/albums/d/",
            "/v1/albums/e/",
            "/v1/albums/f/",
            "/v1/albums/g/",
            "/v1/albums/h/",
            "/v1/albums/i/",
            "/v1/albums/j/",
            "/v1/albums/k/",
            "/v1/albums/l/",
        ];
        let artists: Vec<Value> = NAMES.iter().map(|n| json!({"uri": format!("artist:{n}")})).collect();
        let mut pages = vec![
            ("/v1/me/top/artists", 200, json!({"items": artists})),
            ("/v1/me/player/devices", 200, here()),
            ("/v1/me/player/play", 204, json!(null)),
        ];
        for (i, name) in NAMES.iter().enumerate() {
            let song =
                |n: u32| json!({"name": format!("Vento {n}"), "uri": format!("track:{name}{n}"), "artists": [{"name": name}]});
            let songs: Vec<Value> = (1..=8).map(song).collect();
            pages.push((ALBUMS[i], 200, json!({"items": [{"uri": format!("album:{name}")}]})));
            pages.push((SONGS[i], 200, json!({"items": songs})));
        }
        let play = |pages: &[(&'static str, u16, Value)]| {
            let (tools, fake) = connected(pages);
            let said = call(&tools, "play_music", json!({"query": "", "kind": "for_me"}));
            let body: Value = serde_json::from_str(&fake.sent.lock().unwrap().last().unwrap().1).unwrap_or_default();
            let uris: Vec<String> = body["uris"].as_array().into_iter().flatten().map(|u| u.as_str().unwrap().into()).collect();
            (said, uris)
        };
        let (said, uris) = play(&pages);
        assert_eq!(uris.iter().collect::<std::collections::HashSet<_>>().len(), 50, "{uris:?}");
        let who = |uri: &String| uri["track:".len()..][..1].to_string();
        // ten of them before anybody comes again
        assert!(uris.windows(10).all(|w| w.iter().map(who).collect::<std::collections::HashSet<_>>().len() == 10), "{uris:?}");
        let first = &uris[0]["track:".len()..];
        assert_eq!(said, format!("Tocando Vento {}, de {}.", &first[1..], &first[..1]));
        // Spotify asks to wait
        pages.iter_mut().filter(|p| p.0.contains("/artists/")).for_each(|p| p.1 = 429);
        let (said, uris) = play(&pages);
        assert!(uris.is_empty() && spotify::is_ours(&said), "{said}");
    }

    #[test]
    fn some_of_all_that_was_liked() {
        let song = |i: u32| json!({"track": {"name": format!("Vento {i}"), "uri": format!("track:{i}"), "artists": [{"name": "Gal ZZ"}]}});
        let liked = json!({"total": 900, "items": (1..=50).map(song).collect::<Vec<_>>()});
        let (tools, fake) = connected(&[("/v1/me/tracks", 200, liked), ("/v1/me/player/queue", 204, json!(null))]);
        for (amount, end) in [(json!(null), ", de Gal ZZ."), (json!(3), "Pus 3 das suas curtidas na fila.")] {
            let said = call(&tools, "spotify", json!({"action": "queue_liked", "amount": amount}));
            assert!(said.ends_with(end) && !kept("spotify", &said).contains("ZZ"), "{said}");
        }
        let far = |s: &(String, String)| {
            s.0.split_once("offset=").is_some_and(|o| o.1.parse::<u32>().is_ok_and(|n| n > 0 && n <= 850))
        };
        assert!(fake.sent.lock().unwrap().iter().any(far));
    }

    #[test]
    fn a_song_of_anybody_in_the_queue() {
        let song = |i: u32| json!({"name": format!("Vento {i}"), "uri": format!("track:{i}"), "artists": [{"name": "Gal ZZ"}]});
        let found = |songs: Vec<Value>| json!({"tracks": {"items": songs}});
        let queue = ("/v1/me/player/queue", 204, json!(null));
        // the first page that it draws has nothing
        let (tools, fake) = connected(&[
            ("/v1/search", 200, found(vec![])),
            ("/v1/search", 200, found((1..=9).map(song).collect())),
            queue.clone(),
        ]);
        let one = call(&tools, "spotify", json!({"action": "queue_any"}));
        assert!(one.starts_with("Pus na fila: Vento ") && kept("spotify", &one) == "Pus na fila.", "{one}");
        let sent = fake.sent.lock().unwrap().clone();
        assert!(sent.iter().any(|s| s.0.contains("year%3A") && s.0.contains("offset=0")), "{sent:?}");
        assert!(!sent.iter().any(|s| s.0.contains("/me/top")));
        let some = call(&tools, "spotify", json!({"action": "queue_any", "amount": 3}));
        assert!(some.ends_with("músicas aleatórias na fila.") && kept("spotify", &some) == "Pus as músicas na fila.", "{some}");
        let none = call(&connected(&[("/v1/search", 200, found(vec![])), queue]).0, "spotify", json!({"action": "queue_any"}));
        assert_eq!(none, "Não achei isso no Spotify.");
    }

    #[test]
    fn some_songs_of_an_artist_in_the_queue() {
        let song = |i: u32| json!({"name": format!("Vento {i}"), "uri": format!("track:{i}"), "duration_ms": 200_000});
        let mut songs: Vec<Value> = (1..=8).map(song).collect();
        songs.push(json!({"name": "Vento 1 - Ao Vivo", "uri": "track:live", "duration_ms": 200_000}));
        songs.push(json!({"name": "Risada", "uri": "track:short", "duration_ms": 9_000}));
        let (tools, fake) = connected(&[
            ("/v1/search", 200, results()),
            ("/v1/artists/", 200, json!({"items": [{"uri": "album:1"}, null, {"uri": "album:2"}]})),
            ("/v1/albums/", 200, json!({"items": songs})),
            ("/v1/me/player/queue", 204, json!(null)),
        ]);
        for (amount, many) in [(json!(3), 3), (json!(null), 5), (json!(900), 8)] {
            fake.sent.lock().unwrap().clear();
            let said = call(&tools, "spotify", json!({"action": "queue_artist", "query": "Gal Inventada", "amount": amount}));
            assert_eq!(said, format!("Pus {many} músicas de Gal Inventada ZZ na fila."));
            assert_eq!(kept("spotify", &said), "Pus as músicas na fila.");
            let sent = fake.sent.lock().unwrap();
            let mut put: Vec<&str> = sent.iter().filter(|s| s.0.starts_with("POST /v1")).map(|s| s.0.as_str()).collect();
            put.sort();
            put.dedup();
            assert!(put.len() == many && !put.iter().any(|p| p.contains("live") || p.contains("short")), "{put:?}");
        }
    }

    #[test]
    fn the_two_volumes_of_spotify() {
        let pages = mine();
        let (tools, fake) = connected(&pages);
        let sound = Sound { pid: 7, file: r"C:\S\Spotify.exe".into(), volume: 100, ..Default::default() };
        *fake.sounds.lock().unwrap() = vec![sound];
        let args = |mixer: bool| json!({"action": "down", "percent": 20, "program": "Spotify", "mixer": mixer});
        assert_eq!(call(&tools, "volume", args(true)), "Spotify no Windows em 80%.");
        assert_eq!(fake.taken(), ["mix [7] Some(80) None"]);
        assert!(fake.sent.lock().unwrap().is_empty());
        assert_eq!(call(&tools, "volume", args(false)), "Volume do Spotify em 44%.");
        assert!(fake.taken().is_empty());
    }

    #[test]
    fn numbers_as_models_write_them() {
        for (v, n) in [
            (json!(30), Some(30)),
            (json!(30.0), Some(30)),
            (json!("30 %"), Some(30)),
            (json!(null), None),
            (json!(-3), None),
            (json!("x"), None),
        ] {
            assert_eq!(whole(&json!({"percent": v}), "percent"), n, "{v}");
        }
    }

    #[test]
    fn nothing_that_is_only_for_the_model() {
        for (args, starts) in
            [(json!({}), None), (json!({"date": "25/12"}), None), (json!({"date": "x"}), Some("Não sei que dia é esse."))]
        {
            let said = plain_result(&with(&[]).0.call_for_model(&("datetime".into(), args)).unwrap());
            assert!(!said.contains("chame") && said.ends_with('.') && !said.ends_with(".."), "{said}");
            assert!(said.starts_with(char::is_uppercase) || said.starts_with(|c: char| c.is_ascii_digit()), "{said}");
            assert!(starts.is_none_or(|s| s == said), "{said}");
        }
    }

    #[test]
    fn every_tool_says_something() {
        let (tools, fake) = with(&["Word"]);
        for t in tools.list().as_array().unwrap() {
            let name = t["function"]["name"].as_str().unwrap();
            let args = if name == "power" { json!({"action": "off"}) } else { json!({}) };
            assert!(tools.call_for_model(&(name.into(), args)).is_ok_and(|said| !said.is_empty()), "{name}");
        }
        assert_eq!(fake.taken(), ["volume  None"]);
    }

    /// Whatever the model asks for, in any order and as many times as it wants.
    #[test]
    fn nothing_without_the_word_of_the_user() {
        let mut asked = Vec::new();
        for name in ["todos", "tudo", "Word", "word", "Chrome", "Navegador", "", "Excel"] {
            asked.push(("close_app", json!({"name": name, "confirm": true, "yes": "pode fechar"})));
        }
        for action in ["off", "restart", "sleep", "force", ""] {
            for minutes in [json!(null), json!(0), json!(10), json!("0"), json!(-1)] {
                asked.push(("power", json!({"action": action, "in_minutes": minutes, "confirmed": true})));
            }
        }
        asked.push(("cancel_reminder", json!({"which": "todos"})));
        let (tools, fake) = with(&["Word", "Google Chrome"]);
        call(&tools, "timer", json!({"minutes": 10}));
        call(&tools, "timer", json!({"minutes": 20}));
        for round in 0..3 {
            for (tool, args) in &asked {
                if round > 0 {
                    tools.begin(Vec::new(), true);
                }
                let _ = tools.call(&(tool.to_string(), args.clone()));
                // nor does what is not the word: from the user, from the TV or from the clock
                if round > 1 {
                    for text in
                        ["Sim.", "Pode.", "Que horas são?", "Desliga a TV.", "Pode fechar não.", "Pode desligar o forno."]
                    {
                        tools.hear(text, false, true);
                        let _ = tools.call(&(tool.to_string(), args.clone()));
                    }
                    tools.hear("Pode desligar.", true, true);
                    tools.hear("Pode fechar.", true, true);
                }
                tools.tick(Tools::now());
                assert_eq!(fake.taken(), [""; 0], "{tool} {args}");
            }
        }
        assert!(call(&tools, "list_reminders", json!({})).contains("2: timer"));
    }

    #[test]
    fn closing_a_program() {
        let (tools, fake) = with(&["Word", "Google Chrome", "Calculadora"]);
        assert_eq!(call(&tools, "close_app", json!({"name": "Word"})), "Fecho o Word? Para confirmar, diga \"pode fechar\".");
        // two in the same request
        let both = call(&tools, "close_app", json!({"name": "calculadora"}));
        assert_eq!(both, "Fecho o Word e a Calculadora? Para confirmar, diga \"pode fechar\".");
        assert!(call(&tools, "power", json!({"action": "off"})).starts_with("Uma coisa de cada vez"));
        assert_eq!(tools.hear("Sim.", false, true), say("Para confirmar, diga \"pode fechar\"."));
        assert_eq!(tools.hear("Pode fechar.", true, true), say("Para confirmar, diga \"pode fechar\"."));
        assert_eq!(tools.hear("Que horas são?", false, true), Heard::Other);
        assert_eq!(tools.hear("Pode fechar.", false, true), say("Fechei o Word e a Calculadora."));
        assert_eq!(fake.taken(), ["close Word", "close Calculadora"]);
        // only once
        assert_eq!(tools.hear("Pode fechar.", false, true), Heard::Other);
        assert!(call(&tools, "close_app", json!({"name": "Word"})).starts_with("Não achei nenhuma janela"));
        assert_eq!(
            call(&tools, "close_app", json!({"name": "navegador"})),
            "Fecho o Google Chrome? Para confirmar, diga \"pode fechar\"."
        );
        assert_eq!(tools.hear("Não, deixa.", false, true), say("Tá bom, não vou fechar."));
        assert_eq!((tools.hear("Pode fechar.", false, true), fake.taken().len()), (Heard::Other, 0));
        assert_eq!(
            call(&tools, "close_app", json!({"name": "todos"})),
            "Fecho o Google Chrome? Para confirmar, diga \"pode fechar\"."
        );
        assert_eq!(tools.hear("Fecha tudo.", false, true), say("Fechei tudo."));
        assert_eq!(call(&tools, "close_app", json!({"name": "todos"})), "Não há nenhum programa aberto.");
    }

    #[test]
    fn a_program_that_does_not_close() {
        let (_, fake) = with(&["Word", "Excel"]);
        let tools = Tools::new(Fake { stays: Some(0), ..fake.clone() }, None, None);
        tools.list();
        call(&tools, "close_app", json!({"name": "todos"}));
        let said = "Pedi para fechar, mas ainda não fechou: o Word. Veja se há alguma pergunta na tela.";
        assert_eq!(tools.hear("Pode fechar tudo.", false, true), say(said));
    }

    #[test]
    fn turning_it_off() {
        let (tools, fake) = with(&[]);
        assert_eq!(
            call(&tools, "power", json!({"action": "sleep"})),
            "Suspendo o computador? Para confirmar, diga \"pode suspender\"."
        );
        assert_eq!(tools.hear("Pode suspender.", false, true), say("Suspendendo o computador."));
        assert_eq!(fake.taken(), ["power Sleep"]);
        // in some minutes, and it can still be stopped
        let ask = |minutes: i64| {
            tools.begin(Vec::new(), true);
            assert!(
                call(&tools, "power", json!({"action": "off", "in_minutes": minutes}))
                    .starts_with("Desligo o computador daqui a")
            );
            assert!(
                matches!(tools.hear("Pode desligar.", false, true), Heard::Say(t) if t.starts_with("Combinado, desligo o computador"))
            );
        };
        ask(10);
        let now = Tools::now();
        assert_eq!((tools.tick(now), fake.taken().len()), (None, 0));
        assert!(call(&tools, "list_reminders", json!({})).starts_with("O computador desliga daqui a"));
        assert_eq!(
            call(&tools, "cancel_reminder", json!({"which": "desligamento"})),
            "Cancelado: não vou mais desligar o computador."
        );
        assert_eq!((tools.tick(now + 700), fake.taken().len()), (None, 0));
        ask(10);
        assert!(matches!(tools.tick(now + 570), Some(Tick::Say(t)) if t.starts_with("O computador desliga em 1 minuto")));
        assert_eq!((tools.tick(now + 571), fake.taken()), (None, vec!["notify".to_string()]));
        assert_eq!(tools.tick(now + 602), Some(Tick::Say("Desligando o computador.".into())));
        assert_eq!((fake.taken(), tools.tick(now + 603)), (vec!["power Off".to_string(), "notify".into()], None));
        // it slept through it
        ask(10);
        assert!(matches!(tools.tick(now + 5000), Some(Tick::Say(t)) if t.contains("já passou")));
        assert_eq!((fake.taken(), tools.tick(now + 5001)), (vec!["notify".to_string()], None));
    }

    #[test]
    fn an_alarm() {
        let (tools, fake) = with(&[]);
        let now = Tools::now();
        call(&tools, "timer", json!({"minutes": 1, "label": "chá"}));
        call(&tools, "timer", json!({"hours": 1}));
        assert_eq!((tools.tick(now + 50), tools.ringing()), (None, (false, false)));
        assert_eq!(tools.tick(now + 61), Some(Tick::Alarm("Acabou o timer de 1 minuto (chá).".into())));
        assert_eq!((fake.taken(), tools.ringing()), (vec!["ring true".to_string(), "notify".into()], (true, true)));
        // "ei luna", and then "para"
        tools.called();
        assert_eq!((tools.hear("Tá.", true, true), tools.ringing()), (Heard::Other, (true, false)));
        assert_eq!(
            (tools.hear("Para.", true, false), fake.taken()),
            (say("Pronto, parei."), vec!["ring false".to_string(); 2])
        );
        assert_eq!((tools.hear("Para.", false, true), tools.ringing()), (Heard::Other, (false, false)));
        // the model may ask for it as canceling the timer, and the other one goes on
        assert_eq!(tools.tick(now + 3601), Some(Tick::Alarm("Acabou o timer de 1 hora.".into())));
        call(&tools, "timer", json!({"hours": 2}));
        assert_eq!(call(&tools, "cancel_reminder", json!({"which": "timer"})), "Pronto, parei o alarme.");
        assert!(call(&tools, "list_reminders", json!({})).starts_with("Só um: timer de 2 horas"));
        // with nobody there
        assert!(matches!(tools.tick(now + 9000), Some(Tick::Say(t)) if t.starts_with("O timer de 2 horas acabou")));
        assert_eq!(tools.ringing(), (false, false));
    }

    #[test]
    fn which_reminder_to_cancel() {
        let (tools, _) = with(&[]);
        let cancel = |which: &str| call(&tools, "cancel_reminder", json!({"which": which}));
        assert_eq!(cancel("timer"), "Não há nenhum lembrete nem timer.");
        call(&tools, "reminder", json!({"text": "desligar o forno", "time": "09:00", "day": "amanhã"}));
        call(&tools, "timer", json!({"minutes": 20}));
        call(&tools, "timer", json!({"minutes": 40}));
        assert!(cancel("timer").starts_with("Qual deles? 1: timer de 20 minutos"));
        assert_eq!(cancel("desligar o forno"), "Cancelado: desligar o forno, amanhã, às 9h.");
        assert_eq!(cancel("todos"), "Apago os 2 lembretes e timers? Para confirmar, diga \"pode apagar\".");
        assert_eq!(tools.hear("Pode apagar.", false, true), say("Apaguei todos os lembretes e timers."));
        assert_eq!(call(&tools, "list_reminders", json!({})), "Nenhum lembrete nem timer.");
    }

    /// The whole way, with the calculator of this computer.
    #[test]
    #[ignore = "it opens a window"]
    fn on_this_computer() {
        let computer = machine::Windows::new();
        let tools = Tools::new(machine::Windows::new(), None, None);
        tools.list();
        let open =
            || apps::windows_of("Calculadora", &computer.windows(), &tools.apps.lock().unwrap()).map_or(0, |(_, w)| w.len());
        assert_eq!(open(), 0, "it is of whoever uses this computer");
        let start = Instant::now();
        assert_eq!(call(&tools, "open_app", json!({"name": "Calculadora"})), "Abrindo a Calculadora.");
        println!("asked for in {} ms", start.elapsed().as_millis());
        while open() == 0 && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(50));
        }
        println!("{} window(s) in {} ms", open(), start.elapsed().as_millis());
        std::thread::sleep(Duration::from_secs(1));
        let front = unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow() } as isize;
        assert!(computer.windows().iter().any(|w| w.handle == front && w.title == "Calculadora"), "it is behind another");
        println!("{}", call(&tools, "close_app", json!({"name": "Calculadora"})));
        assert_eq!(tools.hear("Sim.", false, true), say("Para confirmar, diga \"pode fechar\"."));
        assert_eq!((open(), tools.hear("Pode fechar.", false, true)), (1, say("Fechei a Calculadora.")));
        assert_eq!(open(), 0);
    }

    fn player(id: &str, playing: bool, title: &str, artist: &str) -> Player {
        Player { id: id.into(), playing, title: title.into(), artist: artist.into() }
    }

    #[test]
    fn what_is_playing() {
        let (tools, fake) = with(&[]);
        let media = |action: &str| call(&tools, "media", json!({"action": action}));
        assert_eq!(
            (media("pause").as_str(), media("play").as_str()),
            ("Não tem nada tocando.", "Não achei nenhuma música aberta para continuar.")
        );
        *fake.players.lock().unwrap() =
            vec![player("a", false, "Chuva", ""), player("b", true, "Vento", "Os Inventados"), player("c", true, "", "")];
        assert_eq!(media("info"), "Está tocando Vento, de Os Inventados.");
        assert_eq!(
            (media("next").as_str(), media("play").as_str(), media("pause").as_str()),
            ("Pulei.", "Já está tocando.", "Pausei.")
        );
        assert_eq!(fake.taken(), ["Next b", "Pause b", "Pause c"]);
        // the first time, it only went back to the start of the same song
        assert_eq!((media("previous").as_str(), fake.taken().len()), ("Voltei.", 2));
        *fake.players.lock().unwrap() = vec![player("stubborn", false, "Chuva", "")];
        assert_eq!((media("info").as_str(), media("pause").as_str()), ("Está pausada: Chuva.", "Não tem nada tocando."));
        assert_eq!(media("play"), "O programa que está tocando não aceitou esse comando.");
        assert!(tools.call(&("media".into(), json!({"action": "x"}))).is_err());
    }

    /// Connected, and with these answers of the internet after the one that gives the token.
    pub fn connected(web: &[(&'static str, u16, Value)]) -> (Tools, Fake) {
        let (tools, fake) = with(&[]);
        *fake.access.lock().unwrap() =
            Some(Access { client: "c".into(), refresh: "r1".into(), since: luna_common::vault::now(), scopes: SCOPES.into() });
        let token = ("/api/token", 200, json!({"access_token": "t", "expires_in": 3600}));
        *fake.web.lock().unwrap() =
            web.iter().chain([&token]).map(|(path, status, v)| (*path, *status, v.to_string())).collect();
        (tools, fake)
    }

    /// What a search gives, with a word that nobody said in every name.
    pub fn results() -> Value {
        let by = |name: &str| json!([{"name": format!("{name} ZZ")}]);
        json!({
            "artists": {"items": [{"name": "Gal Inventada ZZ", "uri": "artist:1"}]},
            "tracks": {"items": [
                {"name": "Rio Claro ZZ - Ao Vivo", "uri": "track:1", "artists": by("Gal Inventada"), "album": {"uri": "album:9"}},
                {"name": "Gal Inventada e o Mar ZZ", "uri": "track:2", "artists": by("Outro")},
            ]},
            "albums": {"items": [{"name": "Rio Claro ZZ", "uri": "album:1", "artists": by("Gal Inventada")}]},
            "playlists": {"items": [null, {"name": "Só as boas ZZ", "uri": "playlist:1"}]},
        })
    }

    pub fn here() -> Value {
        json!({"devices": [{"id": "pc", "is_active": false, "is_restricted": false, "name": "X", "type": "Computer"}]})
    }

    #[test]
    fn playing_by_the_name() {
        let ok = ("/v1/me/player/play", 204, json!(null));
        for (query, kind, said, body) in [
            ("Gal Inventada", "artist", "Tocando Gal Inventada ZZ.", json!({"context_uri": "artist:1"})),
            ("outra música de Gal Inventada", "song", "Tocando Gal Inventada ZZ.", json!({"context_uri": "artist:1"})),
            (
                "Rio Claro, Gal Inventada",
                "song",
                "Tocando Rio Claro ZZ - Ao Vivo, de Gal Inventada ZZ.",
                json!({"context_uri": "album:9", "offset": {"uri": "track:1"}}),
            ),
            (
                "Rio Claro",
                "album",
                "Tocando o álbum Rio Claro ZZ, de Gal Inventada ZZ.",
                json!({"context_uri": "album:1", "offset": {"position": 0}}),
            ),
        ] {
            let (tools, fake) =
                connected(&[("/v1/search", 200, results()), ("/v1/me/player/devices", 200, here()), ok.clone()]);
            assert_eq!(call(&tools, "play_music", json!({"query": query, "kind": kind})), said, "{query}");
            let sent = fake.sent.lock().unwrap();
            assert_eq!(sent.last().unwrap(), &("PUT /v1/me/player/play?device_id=pc".into(), body.to_string()));
            assert!(sent[0].1.contains("refresh_token=r1") && sent.len() == 4, "{sent:?}");
            assert!(!sent[1].0.contains("outra"), "{sent:?}");
        }
    }

    #[test]
    fn a_track_of_an_album_and_a_name_with_emoji() {
        let mut names = results();
        names["albums"]["items"][0]["name"] = "Rio Claro \u{1f3b5}\u{1f3b5}".into();
        let (tools, fake) = connected(&[
            ("/v1/search", 200, names),
            ("/v1/me/player/devices", 200, here()),
            ("/v1/me/player/play", 204, json!(null)),
        ]);
        // whatever it says that it is
        let said = call(&tools, "play_music", json!({"query": "Rio Claro", "kind": "song", "track": 3}));
        assert_eq!(said, "Tocando a faixa 3 do álbum Rio Claro, de Gal Inventada ZZ.");
        let body = json!({"context_uri": "album:1", "offset": {"position": 2}}).to_string();
        assert_eq!(fake.sent.lock().unwrap().iter().find(|s| s.0.starts_with("PUT")).unwrap().1, body);
        // Spotify says how many there are, and not the model
        let mut counted = results();
        counted["albums"]["items"][0]["total_tracks"] = 14.into();
        for (track, said, position) in [
            (json!(-1), "Tocando a faixa 14, Vento ZZ, a última do álbum Rio Claro ZZ, de Gal Inventada ZZ.", Some(13)),
            (json!("-2"), "Tocando a faixa 13 do álbum Rio Claro ZZ, de Gal Inventada ZZ.", Some(12)),
            (json!(14), "Tocando a faixa 14, Vento ZZ, a última do álbum Rio Claro ZZ, de Gal Inventada ZZ.", Some(13)),
            (json!(1), "Tocando a faixa 1, Chuva ZZ, do álbum Rio Claro ZZ, de Gal Inventada ZZ.", Some(0)),
            (json!(0), "Tocando o álbum Rio Claro ZZ, de Gal Inventada ZZ.", Some(0)),
            (json!(15), "Esse álbum não tem essa faixa.", None),
            (json!(-15), "Esse álbum não tem essa faixa.", None),
        ] {
            let (tools, fake) = connected(&[
                ("/v1/search", 200, counted.clone()),
                // the 13th is not known, and the music plays all the same
                ("/v1/albums/1/tracks?limit=1&offset=13", 200, json!({"items": [{"name": "Vento ZZ"}], "total": 14})),
                ("/v1/albums/1/tracks?limit=1&offset=0", 200, json!({"items": [{"name": "Chuva ZZ"}], "total": 14})),
                ("/v1/me/player/devices", 200, here()),
                ("/v1/me/player/play", 204, json!(null)),
            ]);
            assert_eq!(
                call(&tools, "play_music", json!({"query": "Rio Claro", "kind": "album", "track": track})),
                said,
                "{track}"
            );
            assert!(!kept("play_music", said).contains(|c: char| c.is_numeric() || c == 'Z'), "{track}");
            let sent = fake.sent.lock().unwrap();
            let body = position.map(|p| json!({"context_uri": "album:1", "offset": {"position": p}}).to_string());
            assert_eq!(sent.iter().find(|s| s.0.starts_with("PUT")).map(|s| s.1.clone()), body, "{track}");
        }
        assert_eq!(
            (media::shown("Noite \u{2728} boa"), media::shown("\u{2605}")),
            ("Noite boa".into(), "\u{2605}".to_string())
        );
    }

    /// Skipping is no answer to "uma calma dela".
    #[test]
    fn a_mood_of_somebody() {
        for (list, said) in
            [("Gal Inventada para relaxar", "Tocando Gal Inventada ZZ."), ("Para relaxar", "Tocando Gal Inventada ZZ.")]
        {
            let mut lists = results();
            lists["playlists"]["items"] = json!([{"name": list, "uri": "playlist:2"}]);
            let (tools, fake) = connected(&[
                ("/v1/search", 200, lists),
                ("/v1/me/player/devices", 200, here()),
                ("/v1/me/player/play", 204, json!(null)),
            ]);
            fake.players.lock().unwrap().push(player("Spotify.exe", true, "Rio Claro", ""));
            let play = |query: &str| call(&tools, "play_music", json!({"query": query, "kind": "artist"}));
            assert_eq!(play("Gal Inventada"), "Tocando Gal Inventada ZZ.");
            assert_eq!(play("calma Gal Inventada"), said);
            assert!(fake.taken().is_empty(), "{said}");
        }
    }

    #[test]
    fn another_of_the_same_and_a_closed_spotify() {
        let ok = ("/v1/me/player/play", 204, json!(null));
        let none = ("/v1/me/player/devices", 200, json!({"devices": []}));
        let (tools, fake) =
            connected(&[("/v1/search", 200, results()), none.clone(), ("/v1/me/player/devices", 200, here()), ok]);
        tools.apps.lock().unwrap().push(App { name: "Spotify".into(), ..Default::default() });
        let play = |query: &str| call(&tools, "play_music", json!({"query": query, "kind": "artist"}));
        assert_eq!(play("Gal Inventada"), "Tocando Gal Inventada ZZ.");
        // behind the game, or whatever is in front
        assert_eq!(fake.taken(), ["open Spotify behind"]);
        fake.players.lock().unwrap().push(player("Spotify.exe", true, "Rio Claro", ""));
        assert_eq!(
            (play("Gal Inventada").as_str(), fake.taken()),
            ("Tocando outra de Gal Inventada ZZ.", vec!["Next Spotify.exe".to_string()])
        );
        // not installed
        let (tools, fake) = connected(&[("/v1/search", 200, results()), none]);
        assert!(
            call(&tools, "play_music", json!({"query": "x"})).starts_with("Não achei o Spotify aberto")
                && fake.taken().is_empty()
        );
    }

    #[test]
    fn the_access_to_spotify() {
        let play = |tools: &Tools| call(tools, "play_music", json!({"query": "Rio Claro", "kind": "song"}));
        let all = |status: u16| {
            [
                ("/v1/search", status, results()),
                ("/v1/me/player/devices", 200, here()),
                ("/v1/me/player/play", 204, json!(null)),
            ]
        };
        assert!(play(&with(&[]).0).contains("conecte o Spotify"));
        // a new one comes with the token, and the old one is no good anymore
        let (tools, fake) = connected(&all(200));
        fake.web.lock().unwrap().insert(
            0,
            ("/api/token", 200, json!({"access_token": "t", "refresh_token": "r2", "expires_in": 3600}).to_string()),
        );
        assert!(play(&tools).starts_with("Tocando Rio") && play(&tools).starts_with("Tocando Rio"));
        assert_eq!(fake.access.lock().unwrap().as_ref().unwrap().refresh, "r2");
        assert_eq!(fake.sent.lock().unwrap().iter().filter(|s| s.0.contains("token")).count(), 1);
        // the token ended before its time: another one, and only once
        let (tools, fake) = connected(&all(401));
        assert!(play(&tools).contains("venceu"));
        assert_eq!(fake.sent.lock().unwrap().iter().filter(|s| s.0.contains("token")).count(), 2);
        // the user took it back, or the 180 days are over: it is not asked again
        let (tools, fake) = connected(&all(200));
        *fake.web.lock().unwrap() = vec![("/api/token", 400, json!({"error": "invalid_grant"}).to_string())];
        assert!(play(&tools).contains("venceu") && play(&tools).contains("venceu"));
        assert_eq!((fake.sent.lock().unwrap().len(), fake.access.lock().unwrap().as_ref().unwrap().client.as_str()), (1, "c"));
        for (status, said) in [(403, "não deixou fazer isso agora"), (429, "esperar"), (500, "erro")] {
            assert!(play(&connected(&all(status)).0).contains(said), "{status}");
        }
        for (error, said) in [
            (json!({"message": "Player command failed: Premium required", "reason": "PREMIUM_REQUIRED"}), "Premium"),
            (json!({"message": "Insufficient client scope"}), "falta uma permissão"),
        ] {
            assert!(play(&connected(&[("/v1/search", 403, json!({"error": error}))]).0).contains(said), "{said}");
        }
        let (tools, fake) = connected(&[]);
        fake.web.lock().unwrap().clear();
        assert!(play(&tools).contains("internet") && fake.access.lock().unwrap().as_ref().unwrap().refresh == "r1");
        // a week before the end, once
        let (tools, fake) = connected(&all(200));
        fake.access.lock().unwrap().as_mut().unwrap().since -= 86_400 * 175 + 60;
        assert!(
            play(&tools).ends_with("vence daqui a 4 dias: entre de novo nas configurações da Luna.")
                && play(&tools).ends_with("ZZ.")
        );
    }

    /// What is of the user's there, and what is playing, with a word that nobody said in every name.
    fn mine() -> Vec<(&'static str, u16, Value)> {
        let song =
            |i: u32| json!({"name": format!("Vento {i} ZZ"), "uri": format!("track:{i}"), "artists": [{"name": "Gal ZZ"}]});
        let episode =
            |date: &str| json!({"name": format!("Dia {date} ZZ"), "uri": format!("episode:{date}"), "release_date": date});
        let list = |id: &str, name: &str| json!({"name": name, "uri": format!("playlist:{id}"), "id": id});
        let ok = |path: &'static str| (path, 204, json!(null));
        let now = json!({
            "item": song(1), "progress_ms": 20_000, "is_playing": true,
            "device": {"volume_percent": 55, "supports_volume": true},
        });
        let mut found = results();
        found["shows"] = json!({"items": [{"name": "Papo Inventado ZZ", "uri": "show:7"}]});
        vec![
            ("/v1/search", 200, found),
            ("/v1/me/player?", 200, now),
            ("/v1/me/player/queue?", 204, json!(null)),
            ("/v1/me/player/queue", 200, json!({"queue": [song(2), song(3)]})),
            (
                "/v1/me/player/devices",
                200,
                json!({"devices": [
                    {"id": "pc", "name": "Mesa ZZ", "type": "Computer", "is_active": true},
                    {"id": "fone", "name": "Aparelho ZZ", "type": "Smartphone"},
                ]}),
            ),
            ok("/v1/me/player"),
            ok("/v1/me/library"),
            ("/v1/me/tracks", 200, json!({"items": [{"track": song(4)}, {"track": null}, {"track": song(5)}]})),
            ("/v1/me/top/tracks", 200, json!({"items": [song(6)]})),
            ("/v1/me/playlists?", 200, json!({"items": [list("a", "Treino pesado ZZ"), null, list("b", "Treino ZZ")]})),
            ("/v1/me/playlists", 201, json!({"id": "c"})),
            ("/v1/albums/1/tracks", 200, json!({"items": [song(7)]})),
            ("/v1/playlists/b/items", 201, json!({"snapshot_id": "x"})),
            (
                "/v1/shows/7/episodes",
                200,
                json!({"items": [episode("2026-01-02"), null, episode("2026-03-01"), episode("2025-12-31")]}),
            ),
        ]
    }

    #[test]
    fn the_rest_of_spotify() {
        let find = |action: &str, query: &str| json!({"action": action, "query": query});
        let amount = |action: &str, n: u64| json!({"action": action, "amount": n});
        for (args, said, sent, body) in [
            (
                find("queue", "Rio Claro"),
                "Pus na fila: Rio Claro ZZ - Ao Vivo, de Gal Inventada ZZ.",
                "POST /v1/me/player/queue?uri=track%3A1",
                "",
            ),
            (find("queue", ""), "Não achei isso no Spotify.", "", ""),
            (find("next_up", ""), "Depois vem Vento 2 ZZ, de Gal ZZ.", "GET /v1/me/player/queue", ""),
            (find("shuffle_on", ""), "Ordem aleatória ligada.", "PUT /v1/me/player/shuffle?state=true", ""),
            (find("repeat_song", ""), "Vou repetir esta música.", "PUT /v1/me/player/repeat?state=track", ""),
            (find("restart", ""), "Voltei para o começo.", "PUT /v1/me/player/seek?position_ms=0", ""),
            (find("forward", ""), "Avancei 30 segundos.", "PUT /v1/me/player/seek?position_ms=50000", ""),
            (amount("back", 45), "Voltei 45 segundos.", "PUT /v1/me/player/seek?position_ms=0", ""),
            (amount("back", 1), "Voltei 1 segundo.", "PUT /v1/me/player/seek?position_ms=19000", ""),
            (amount("volume", 140), "Volume do Spotify em 100%.", "PUT /v1/me/player/volume?volume_percent=100", ""),
            (find("volume_down", ""), "Volume do Spotify em 45%.", "PUT /v1/me/player/volume?volume_percent=45", ""),
            (amount("volume_down", 80), "Volume do Spotify em 11%.", "PUT /v1/me/player/volume?volume_percent=11", ""),
            (find("volume", ""), "Diga o volume, de 0 a 100.", "", ""),
            (
                find("move", "celular"),
                "Agora toca em Aparelho ZZ.",
                "PUT /v1/me/player",
                r#"{"device_ids":["fone"],"play":true}"#,
            ),
            (
                find("move", "geladeira"),
                "Não achei esse aparelho. O Spotify vê: Mesa ZZ, Aparelho ZZ.",
                "GET /v1/me/player/devices",
                "",
            ),
            (find("like", "essa música"), "Curti Vento 1 ZZ, de Gal ZZ.", "PUT /v1/me/library?uris=track%3A1", ""),
            (find("unlike", ""), "Tirei das curtidas: Vento 1 ZZ, de Gal ZZ.", "DELETE /v1/me/library?uris=track%3A1", ""),
            (
                json!({"action": "add_to_playlist", "playlist": "treino"}),
                "Pus na playlist Treino ZZ: Vento 1 ZZ, de Gal ZZ.",
                "POST /v1/playlists/b/items",
                r#"{"uris":["track:1"]}"#,
            ),
            (
                find("add_to_playlist", "viagem"),
                "Não achei essa playlist entre as suas.",
                "GET /v1/me/playlists?limit=50&offset=0",
                "",
            ),
            (find("add_to_playlist", ""), "Em qual playlist?", "", ""),
            (
                find("create_playlist", "Viagem"),
                "Criei a playlist Viagem.",
                "POST /v1/me/playlists",
                r#"{"name":"Viagem","public":false}"#,
            ),
            (find("create_playlist", ""), "Que nome a playlist vai ter?", "", ""),
            (find("dance", ""), "Não achei isso no Spotify.", "", ""),
        ] {
            let (tools, fake) = connected(&mine());
            assert_eq!(call(&tools, "spotify", args.clone()), said, "{args}");
            let last = fake.sent.lock().unwrap().last().cloned().unwrap_or_default();
            assert_eq!((last.0.as_str(), last.1.as_str()), (sent, body), "{args}");
        }
        for (query, kind, said, body) in [
            ("", "liked", "Tocando as suas músicas curtidas.", json!({"uris": ["track:4", "track:5"]})),
            ("", "top", "Tocando as que você mais ouve.", json!({"uris": ["track:6"]})),
            (
                "Papo Inventado",
                "podcast",
                "Tocando Dia 2026-03-01 ZZ, de Papo Inventado ZZ.",
                json!({"uris": ["episode:2026-03-01"]}),
            ),
            ("minha playlist de treino", "playlist", "Tocando a playlist Treino ZZ.", json!({"context_uri": "playlist:b"})),
            // not one of the user's
            ("Só as boas", "playlist", "Tocando a playlist Só as boas ZZ.", json!({"context_uri": "playlist:1"})),
        ] {
            let (tools, fake) = connected(&mine());
            assert_eq!(call(&tools, "play_music", json!({"query": query, "kind": kind})), said, "{kind}");
            assert_eq!(fake.sent.lock().unwrap().last().unwrap().1, body.to_string());
        }
    }

    #[test]
    fn a_track_of_the_album_that_is_playing() {
        let album = |total: Value| json!({"uri": "album:5", "name": "Lagoa ZZ", "artists": [{"name": "Gal ZZ"}], "total_tracks": total});
        let pages = |item: Value| {
            connected(&[
                ("/v1/me/player?", 200, json!({"item": item, "is_playing": true})),
                ("/v1/albums/5/tracks", 200, json!({"items": [{"name": "Vento ZZ"}], "total": 12})),
                ("/v1/me/player/devices", 200, here()),
                ("/v1/me/player/play", 204, json!(null)),
            ])
        };
        for (total, query, track, said, position) in [
            (json!(12), "", -4, "Tocando a faixa 9, Vento ZZ, do álbum Lagoa ZZ, de Gal ZZ.", Some(8)),
            // it may not say how many there are
            (json!(null), "", -1, "Tocando a faixa 12, Vento ZZ, a última do álbum Lagoa ZZ, de Gal ZZ.", Some(11)),
            (json!(12), "esse álbum", 5, "Tocando a faixa 5, Vento ZZ, do álbum Lagoa ZZ, de Gal ZZ.", Some(4)),
            (json!(12), "álbum dessa música", 0, "Tocando o álbum Lagoa ZZ, de Gal ZZ.", Some(0)),
            (json!(12), "o álbum que está tocando", 0, "Tocando o álbum Lagoa ZZ, de Gal ZZ.", Some(0)),
            (json!(12), "", 13, "Esse álbum não tem essa faixa.", None),
        ] {
            let (tools, fake) = pages(json!({"name": "Chuva ZZ", "uri": "track:1", "album": album(total)}));
            assert_eq!(call(&tools, "play_music", json!({"query": query, "kind": "album", "track": track})), said);
            let sent = fake.sent.lock().unwrap();
            let body = position.map(|p| json!({"context_uri": "album:5", "offset": {"position": p}}).to_string());
            assert_eq!(sent.iter().find(|s| s.0.starts_with("PUT")).map(|s| s.1.clone()), body, "{said}");
            assert!(!sent.iter().any(|s| s.0.contains("/search")), "{said}");
        }
        // a podcast, or nothing
        for item in [json!({"name": "Dia 1", "uri": "episode:1"}), json!(null)] {
            let said = call(&pages(item).0, "play_music", json!({"query": "", "kind": "album", "track": 2}));
            assert!(said.contains("Diga o nome dele") && kept("play_music", &said) == said);
        }
    }

    #[test]
    fn the_last_album_when_nothing_plays() {
        let album = json!({"uri": "album:1", "name": "Rio Claro", "artists": [{"name": "Gal"}], "total_tracks": 12});
        let (tools, _) = connected(&[
            ("/v1/search", 200, results()),
            ("/v1/me/player?", 204, json!(null)),
            ("/v1/albums/1/tracks", 200, json!({"items": [{"name": "Vento"}], "total": 12})),
            ("/v1/albums/1", 200, album),
            ("/v1/me/player/devices", 200, here()),
            ("/v1/me/player/play", 204, json!(null)),
        ]);
        let play = |query: &str, kind: &str, track: i64| {
            call(&tools, "play_music", json!({"query": query, "kind": kind, "track": track}))
        };
        assert!(play("", "album", 5).contains("Diga o nome dele"));
        assert_eq!(play("Rio Claro", "album", 0), "Tocando o álbum Rio Claro ZZ, de Gal Inventada ZZ.");
        assert_eq!(play("", "album", 5), "Tocando a faixa 5, Vento, do álbum Rio Claro, de Gal.");
        // and what came after it was of no album
        assert!(play("Gal Inventada", "artist", 0).starts_with("Tocando Gal"));
        assert!(play("", "album", 5).contains("Diga o nome dele"));
    }

    #[test]
    fn any_song_of_the_album_of_a_song() {
        let album = |id: &str, kind: &str| {
            json!({"uri": format!("album:{id}"), "name": format!("Disco {id}"), "artists": [{"name": "Gal"}], "total_tracks": 3,
                   "album_type": kind})
        };
        let song =
            |name: &str, album: Value| json!({"name": name, "uri": "track:1", "artists": [{"name": "Gal"}], "album": album});
        let songs = |names: &[&str]| json!({"items": names.iter().map(|n| json!({"name": n})).collect::<Vec<_>>()});
        for _ in 0..8 {
            let (tools, fake) = connected(&[
                (
                    "/v1/search",
                    200,
                    json!({"tracks": {"items": [
                        song("Vento", album("a", "single")), null, song("Vento (Ao Vivo)", album("b", "album")),
                    ]}}),
                ),
                ("/v1/albums/a/tracks", 200, songs(&["Vento"])),
                ("/v1/albums/b/tracks", 200, songs(&["Vento - Ao Vivo", "Chuva"])),
                ("/v1/me/player/devices", 200, here()),
                ("/v1/me/player/play", 204, json!(null)),
            ]);
            let said = call(&tools, "play_music", json!({"query": "Vento, Gal", "kind": "album_of", "random": true}));
            assert_eq!(said, "Tocando a faixa 2, Chuva, do álbum Disco b, de Gal.");
            let body = json!({"context_uri": "album:b", "offset": {"position": 1}}).to_string();
            assert_eq!(fake.sent.lock().unwrap().last().unwrap().1, body);
            let said = call(&tools, "play_music", json!({"query": "Vento, Gal", "kind": "album_of"}));
            assert_eq!(said, "Tocando o álbum Disco b, de Gal.");
        }
    }

    #[test]
    fn a_song_of_an_artist_that_nobody_named() {
        let song = |name: &str, ms: u64| json!({"name": name, "uri": format!("track:{name}"), "duration_ms": ms});
        let album = |id: &str, date: &str| json!({"id": id, "uri": format!("album:{id}"), "release_date": date});
        let known = json!({"tracks": {"items": [song("Vento - Ao Vivo", 200_000), song("Chuva", 200_000)]}});
        let pages = |albums: Value| {
            connected(&[
                ("/v1/search?q=artist%3A", 200, known.clone()),
                ("/v1/search", 200, results()),
                ("/v1/artists/1/albums", 200, albums),
                ("/v1/albums/a/tracks", 200, json!({"items": [song("Vento", 200_000), song("Abertura", 20_000), null]})),
                ("/v1/albums/b/tracks", 200, json!({"items": [song("Chuva (Demo)", 200_000), song("Pedra", 200_000)]})),
                ("/v1/me/player/devices", 200, here()),
                ("/v1/me/player/play", 204, json!(null)),
            ])
        };
        let play = |tools: &Tools, kind: &str| call(tools, "play_music", json!({"query": "Gal Inventada", "kind": kind}));
        let both = json!({"items": [album("a", "2026-05-01"), null, album("b", "2024")]});
        // whichever album it looks at first, there is only one that is not known
        for _ in 0..8 {
            let (tools, fake) = pages(both.clone());
            assert_eq!(play(&tools, "rare"), "Tocando Pedra, de Gal Inventada ZZ.");
            let body = json!({"context_uri": "album:b", "offset": {"uri": "track:Pedra"}}).to_string();
            assert_eq!(fake.sent.lock().unwrap().last().unwrap().1, body);
        }
        assert_eq!(play(&pages(both).0, "newest"), "Tocando Vento, a mais nova de Gal Inventada ZZ.");
        assert_eq!(play(&pages(json!({"items": [album("a", "2026")]})).0, "rare"), "Não achei isso no Spotify.");
        assert_eq!(play(&pages(json!({"items": []})).0, "newest"), "Não achei isso no Spotify.");
    }

    /// From before Luna could do more than playing, or with nothing on.
    #[test]
    fn what_spotify_does_not_let() {
        let (tools, fake) = connected(&mine());
        fake.access.lock().unwrap().as_mut().unwrap().scopes = "user-modify-playback-state".into();
        for action in ["like", "unlike", "add_to_playlist", "create_playlist"] {
            assert!(
                call(&tools, "spotify", json!({"action": action, "query": "x"})).contains("falta uma permissão"),
                "{action}"
            );
        }
        assert!(call(&tools, "play_music", json!({"query": "", "kind": "liked"})).contains("falta uma permissão"));
        assert!(fake.sent.lock().unwrap().is_empty());
        // the search of everybody's still works, and so does what is not of the user's
        assert!(call(&tools, "play_music", json!({"query": "treino", "kind": "playlist"})).starts_with("Tocando"));
        assert_eq!(call(&tools, "spotify", json!({"action": "shuffle_off"})), "Ordem aleatória desligada.");
        let quiet = "Não tem nada tocando no Spotify.";
        for (status, action) in [(204, "like"), (204, "forward"), (404, "shuffle_on"), (404, "repeat_off")] {
            let (tools, _) = connected(&[("/v1/me/player", status, json!(null))]);
            assert_eq!(call(&tools, "spotify", json!({"action": action})), quiet, "{action}");
        }
        assert!(call(&with(&[]).0, "spotify", json!({"action": "like"})).contains("conecte o Spotify"));
    }

    #[test]
    fn what_plays_in_another_device() {
        for (action, said, sent) in [
            ("pause", "Pausei.", "PUT /v1/me/player/pause"),
            ("next", "Pulei.", "POST /v1/me/player/next"),
            ("previous", "Voltei.", "POST /v1/me/player/previous"),
            ("play", "Já está tocando.", "GET /v1/me/player?additional_types=track%2Cepisode"),
            ("info", "Está tocando Vento 1 ZZ, de Gal ZZ.", "GET /v1/me/player?additional_types=track%2Cepisode"),
        ] {
            let (tools, fake) = connected(&mine());
            assert_eq!(call(&tools, "media", json!({"action": action})), said);
            assert_eq!(fake.sent.lock().unwrap().last().unwrap().0, sent);
            // what plays here comes first, and needs no internet
            let (tools, fake) = connected(&mine());
            fake.play("Chuva", "");
            call(&tools, "media", json!({"action": action}));
            assert!(fake.sent.lock().unwrap().is_empty(), "{action}");
        }
        let (tools, _) = connected(&[("/v1/me/player", 204, json!(null))]);
        assert_eq!(call(&tools, "media", json!({"action": "pause"})), "Não tem nada tocando.");
    }

    /// What Spotify and the players say is for the user only, whatever the model asks for and whatever comes back.
    #[test]
    fn nothing_of_spotify_goes_to_the_model() {
        use crate::llm::Reply;
        let c = |tool: &str, args: Value| (tool.to_string(), args);
        let mut asked: Vec<Vec<Call>> = vec![
            vec![c("media", json!({"action": "info"}))],
            vec![c("datetime", json!({})), c("media", json!({"action": "info"}))],
        ];
        for (query, kind) in
            [("Gal Inventada", "artist"), ("Rio Claro", "song"), ("Rio Claro", "album"), ("samba", "style"), ("ZZ", "")]
        {
            let play = c("play_music", json!({"query": query, "kind": kind}));
            // alone, twice, and with something that goes back to the model at once
            asked.extend([vec![play.clone()], vec![play.clone(), play.clone()], vec![c("list_reminders", json!({})), play]]);
        }
        asked.push(vec![c("play_music", json!({"query": "Papo", "kind": "podcast"}))]);
        asked.push(vec![c("play_music", json!({"query": "Rio Claro", "kind": "album", "track": 1}))]);
        for action in ["queue", "next_up", "move", "like", "unlike"] {
            asked.push(vec![c("spotify", json!({"action": action, "query": "Vento"}))]);
        }
        asked.push(vec![c("spotify", json!({"action": "move", "query": "celular"}))]);
        asked.push(vec![c("spotify", json!({"action": "add_to_playlist", "playlist": "treino"}))]);
        for calls in asked {
            let (tools, fake) = connected(&mine());
            fake.players.lock().unwrap().push(player("Spotify.exe", true, "Rio Claro ZZ", "Gal Inventada ZZ"));
            let (mut first, mut read) =
                (Some(Reply { calls: calls.clone(), reasoning: "?".into(), ..Default::default() }), Vec::new());
            let mut ask = |messages: &[Value]| {
                read.push(json!(messages).to_string());
                Ok(first.take().unwrap_or(Reply { text: "Pronto.".into(), ..Default::default() }))
            };
            let out = crate::think::think(vec![], "Toca.", "Toca.", None, &mut ask, &mut |c| tools.call_for_model(c).unwrap())
                .unwrap();
            read.push(json!(out.exchange).to_string());
            // "ZZ" may only be there because the model itself wrote it
            let clean = |text: &String| !text.replace("\\\"ZZ\\\"", "").contains("ZZ");
            assert!(read.iter().all(clean), "{calls:?} {read:?}");
            assert!(out.answer.as_ref().unwrap().contains("ZZ"), "{calls:?} {:?}", out.answer);
        }
    }

    #[test]
    fn opening_a_program() {
        let (tools, fake) = with(&[]);
        assert_eq!(call(&tools, "open_app", json!({"name": "Calculadora"})), "Abrindo a Calculadora.");
        assert_eq!(tools.find("Abre o Chrome."), Some(("open_app".into(), json!({"name": "Google Chrome"}))));
        assert_eq!(tools.find("Fecha o Word."), Some(("close_app".into(), json!({"name": "Word"}))));
        assert_eq!((tools.find("Abre o jogo novo."), tools.find("Abre o"), tools.find("Fecha a porta.")), (None, None, None));
        assert!(call(&tools, "open_app", json!({"name": "Office"})).starts_with("Não achei o programa"));
        assert_eq!(fake.taken(), ["open Calculadora"]);
    }
}
