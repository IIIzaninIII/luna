//! What Luna can do. Each tool has a name and arguments in JSON, and gives what to say.

pub mod apps;
mod clock;
mod confirm;
mod day;
pub mod list;
pub mod machine;
mod reminders;
mod time;
mod volume;

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use luna_common::{note, process};
use serde_json::Value;

use crate::llm::Call;
use crate::shortcut::{self, plain};
use apps::App;
use confirm::{Act, Power, Said, Waiting, Yes, how};
use machine::Machine;
use reminders::{Reminders, Which, capital};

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
}

struct Ringing {
    until: Instant,
    sound: bool,
}

pub struct Tools {
    machine: Box<dyn Machine>,
    apps: Mutex<Vec<App>>,
    desk: Mutex<Desk>,
}

/// What was said, when it is an answer to a question of Luna, or to an alarm.
#[derive(Debug, PartialEq)]
pub enum Heard {
    Say(String),
    /// It is another request.
    Other,
}

/// What Luna says with nobody asking.
#[derive(Debug, PartialEq)]
pub enum Tick {
    /// And then it rings.
    Alarm(String),
    Say(String),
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
    pub fn new(machine: impl Machine + 'static, file: Option<PathBuf>) -> Tools {
        let desk = Desk { reminders: file.map(Reminders::open).unwrap_or_default(), ..Default::default() };
        Tools { machine: Box::new(machine), apps: Mutex::default(), desk: Mutex::new(desk) }
    }

    /// Reads the Start menu again, and what the model has to know of the tools.
    pub fn list(&self) -> Value {
        match self.machine.apps() {
            Ok(all) => *self.apps.lock().unwrap() = apps::choose(all, self.machine.browser()),
            Err(e) => note!("{} {e}", process::now()),
        }
        let apps = self.apps.lock().unwrap();
        list::all(&apps::told(&apps))
    }

    /// A whole sentence with a single meaning, which needs no model.
    pub fn find(&self, text: &str) -> Option<Call> {
        shortcut::find(text).or_else(|| shortcut::program(text, self.apps.lock().unwrap().iter().map(|a| a.name.as_str())))
    }

    /// Before the first tool of a request: what the one before it asked about is over.
    pub fn begin(&self) {
        self.desk.lock().unwrap().waiting = None;
    }

    /// Does it, and what to say; or why it failed, for the log.
    pub fn call(&self, (tool, args): &Call) -> Result<String, String> {
        let now = time::now();
        let desk = || self.desk.lock().unwrap();
        match tool.as_str() {
            "datetime" => clock::say(text(args, "what")),
            "volume" => self.machine.volume(text(args, "action"), whole(args, "percent")),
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
            _ => Ok(not_yet(tool).into()),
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
        self.machine.open(&apps[i])?;
        Ok(format!("Abrindo {}.", apps::with_article(&apps[i].name)))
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
                format!("Pedi para fechar, mas ainda não {}: {}. Veja se há alguma pergunta na tela.",
                    if left.len() == 1 { "fechou" } else { "fecharam" }, apps::together(&left))
            }
            None => "Fechei tudo.".into(),
            Some(_) => format!("Fechei {}.", apps::together(&apps::open_now(&windows, &apps))),
        }
    }

    fn reminders(&self, now: i64) -> String {
        let desk = self.desk.lock().unwrap();
        let later = desk.later.as_ref().map(|l| format!("O computador {} daqui a {}.", l.how.verb("a"), time::spell((l.at - now).max(1))));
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

/// Whether the model has something to do with what came out: to say it, or to use another tool.
pub fn goes_on(tool: &str) -> bool {
    ["datetime", "list_reminders", "cancel_reminder"].contains(&tool)
}

fn text<'a>(args: &'a Value, key: &str) -> &'a str {
    args[key].as_str().unwrap_or_default()
}

/// A model may write 30, 30.0, "30" or "30%".
fn whole(args: &Value, key: &str) -> Option<u64> {
    let v = &args[key];
    let n = v.as_f64().or_else(|| v.as_str()?.trim().trim_end_matches('%').trim_end().parse().ok())?;
    (n >= 0.0).then_some(n.round() as u64)
}

/// What works, for "o que você sabe fazer?".
pub const ABOUT: &str = "Digo a hora e a data, mudo o volume, abro e fecho programas, cuido de lembretes e timers, desligo o \
                         computador e converso com você. Tocar música, eu ainda não sei.";

/// Whether it is more than a sentence of `not_yet`.
fn ready(tool: &str) -> bool {
    !["media", "play_music"].contains(&tool)
}

fn not_yet(tool: &str) -> &'static str {
    match tool {
        "media" | "play_music" => "Ainda não sei mexer com música.",
        _ => "Isso eu ainda não sei fazer.",
    }
}

/// What to say when the tool did not work.
pub fn failed(tool: &str) -> &'static str {
    match tool {
        "volume" => "Não consegui mudar o volume.",
        "open_app" => "Não consegui abrir o programa.",
        "timer" | "reminder" => "Não consegui guardar isso, então não vou avisar.",
        "power" => "Não consegui desligar o computador.",
        _ => "Não consegui fazer isso.",
    }
}

#[cfg(test)]
pub mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use super::apps::Window;
    use super::*;

    /// A computer that does nothing, and what it was asked to.
    #[derive(Clone, Default)]
    pub struct Fake {
        pub did: Arc<Mutex<Vec<String>>>,
        windows: Arc<Mutex<Vec<Window>>>,
        /// A program that asks whether to save.
        stays: Option<isize>,
    }

    impl Fake {
        fn note(&self, what: String) {
            self.did.lock().unwrap().push(what);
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
        fn apps(&self) -> Result<Vec<App>, String> {
            let app = |name: &str| App { name: name.into(), id: name.to_lowercase(), file: String::new() };
            Ok(["Word", "Excel", "Google Chrome", "Calculadora"].map(app).into())
        }
        fn open(&self, app: &App) -> Result<(), String> {
            self.note(format!("open {}", app.name));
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
    }

    /// With these programs open.
    pub fn with(names: &[&str]) -> (Tools, Fake) {
        let window = |(i, name): (usize, &&str)| Window { handle: i as isize, title: name.to_string(), id: name.to_lowercase(), ..Default::default() };
        let windows = names.iter().enumerate().map(window).collect();
        let fake = Fake { windows: Arc::new(Mutex::new(windows)), ..Default::default() };
        let tools = Tools::new(fake.clone(), None);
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
    fn numbers_as_models_write_them() {
        for (v, n) in [(json!(30), Some(30)), (json!(30.0), Some(30)), (json!("30 %"), Some(30)), (json!(null), None), (json!(-3), None), (json!("x"), None)] {
            assert_eq!(whole(&json!({"percent": v}), "percent"), n, "{v}");
        }
    }

    #[test]
    fn nothing_that_is_only_for_the_model() {
        for (args, starts) in [(json!({}), None), (json!({"date": "25/12"}), None), (json!({"date": "x"}), Some("Não sei que dia é esse."))] {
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
            let (name, told) = (t["function"]["name"].as_str().unwrap(), t["function"]["description"].as_str().unwrap());
            let args = if name == "power" { json!({"action": "off"}) } else { json!({}) };
            assert!(tools.call_for_model(&(name.into(), args)).is_ok_and(|said| !said.is_empty()), "{name}");
            // what is not here yet is told to the model, for it to use the tool and not to answer by itself
            assert_eq!(told.contains("Ainda não funciona"), not_yet(name).starts_with("Ainda não sei"), "{name}");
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
                    tools.begin();
                }
                let _ = tools.call(&(tool.to_string(), args.clone()));
                // nor does what is not the word: from the user, from the TV or from the clock
                if round > 1 {
                    for text in ["Sim.", "Pode.", "Que horas são?", "Desliga a TV.", "Pode fechar não.", "Pode desligar o forno."] {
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
        assert_eq!(call(&tools, "close_app", json!({"name": "navegador"})), "Fecho o Google Chrome? Para confirmar, diga \"pode fechar\".");
        assert_eq!(tools.hear("Não, deixa.", false, true), say("Tá bom, não vou fechar."));
        assert_eq!((tools.hear("Pode fechar.", false, true), fake.taken().len()), (Heard::Other, 0));
        assert_eq!(call(&tools, "close_app", json!({"name": "todos"})), "Fecho o Google Chrome? Para confirmar, diga \"pode fechar\".");
        assert_eq!(tools.hear("Fecha tudo.", false, true), say("Fechei tudo."));
        assert_eq!(call(&tools, "close_app", json!({"name": "todos"})), "Não há nenhum programa aberto.");
    }

    #[test]
    fn a_program_that_does_not_close() {
        let (_, fake) = with(&["Word", "Excel"]);
        let tools = Tools::new(Fake { stays: Some(0), ..fake.clone() }, None);
        tools.list();
        call(&tools, "close_app", json!({"name": "todos"}));
        let said = "Pedi para fechar, mas ainda não fechou: o Word. Veja se há alguma pergunta na tela.";
        assert_eq!(tools.hear("Pode fechar tudo.", false, true), say(said));
    }

    #[test]
    fn turning_it_off() {
        let (tools, fake) = with(&[]);
        assert_eq!(call(&tools, "power", json!({"action": "sleep"})), "Suspendo o computador? Para confirmar, diga \"pode suspender\".");
        assert_eq!(tools.hear("Pode suspender.", false, true), say("Suspendendo o computador."));
        assert_eq!(fake.taken(), ["power Sleep"]);
        // in some minutes, and it can still be stopped
        let ask = |minutes: i64| {
            tools.begin();
            assert!(call(&tools, "power", json!({"action": "off", "in_minutes": minutes})).starts_with("Desligo o computador daqui a"));
            assert!(matches!(tools.hear("Pode desligar.", false, true), Heard::Say(t) if t.starts_with("Combinado, desligo o computador")));
        };
        ask(10);
        let now = Tools::now();
        assert_eq!((tools.tick(now), fake.taken().len()), (None, 0));
        assert!(call(&tools, "list_reminders", json!({})).starts_with("O computador desliga daqui a"));
        assert_eq!(call(&tools, "cancel_reminder", json!({"which": "desligamento"})), "Cancelado: não vou mais desligar o computador.");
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
        assert_eq!((tools.hear("Para.", true, false), fake.taken()), (say("Pronto, parei."), vec!["ring false".to_string(); 2]));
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
        let tools = Tools::new(machine::Windows::new(), None);
        tools.list();
        let open = || apps::windows_of("Calculadora", &computer.windows(), &tools.apps.lock().unwrap()).map_or(0, |(_, w)| w.len());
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
