//! Reminders and timers: which there are, and how to say them. They go to a file at each change, so that they outlive a
//! fall and a restart of the computer.

use std::path::{Path, PathBuf};

use luna_common::{note, process};
use serde_json::{Value, json};

use super::day::Day;
use super::time;
use crate::shortcut::{number, plain};

/// Of a timer.
const LONGEST: i64 = 100 * 60 * 60;

#[derive(Clone, Debug, PartialEq)]
pub struct Reminder {
    pub at: i64,
    /// What it is about. A timer may be about nothing.
    pub text: String,
    /// Of a timer, how many seconds it was set for.
    pub timer: Option<i64>,
}

impl Reminder {
    /// "timer de 20 minutos (bolo)", or what to remember.
    pub fn name(&self) -> String {
        match self.timer {
            Some(seconds) if self.text.is_empty() => format!("timer de {}", time::spell(seconds)),
            Some(seconds) => format!("timer de {} ({})", time::spell(seconds), self.text),
            None => self.text.clone(),
        }
    }

    fn with_time(&self, now: i64) -> String {
        let when = if self.timer.is_some() { time::left(self.at - now) } else { time::when(self.at, now) };
        format!("{}, {when}", self.name())
    }

    /// When it is time. `late`: it was some time ago, with Luna closed or the computer asleep.
    pub fn alarm(&self, late: bool, now: i64) -> String {
        match (self.timer, late) {
            (Some(_), false) => format!("Acabou o {}.", self.name()),
            (Some(_), true) => format!("O {} acabou {}.", self.name(), time::when(self.at, now)),
            (None, false) => format!("Lembrete: {}.", self.text),
            (None, true) => format!("Este lembrete era para {}: {}.", time::when(self.at, now), self.text),
        }
    }
}

/// Which of them somebody meant.
#[derive(Debug, PartialEq)]
pub enum Which {
    None,
    One(usize),
    /// It may be any of these.
    Some(Vec<usize>),
    All,
}

#[derive(Default)]
pub struct Reminders {
    /// The next one first.
    list: Vec<Reminder>,
    /// The last one that was set.
    last: Option<Reminder>,
    /// None: only in memory.
    file: Option<PathBuf>,
}

impl Reminders {
    pub fn open(file: PathBuf) -> Reminders {
        let list = match std::fs::read(&file) {
            Ok(bytes) => read(&bytes).unwrap_or_else(|| {
                // whoever wrote it may still want what is there
                let kept = file.with_extension("json.broken");
                note!("{} {} cannot be read: it is now {}", process::now(), file.display(), kept.display());
                let _ = std::fs::rename(&file, kept);
                Vec::new()
            }),
            Err(_) => Vec::new(),
        };
        Reminders { list, last: None, file: Some(file) }
    }

    /// All of it or nothing: a fall in the middle leaves the file as it was.
    fn save(&self) -> Result<(), String> {
        let Some(file) = &self.file else { return Ok(()) };
        let list: Vec<Value> = self.list.iter().map(|r| json!({"at": r.at, "text": r.text, "timer": r.timer})).collect();
        let new = file.with_extension("json.new");
        let write = |file: &Path| std::fs::write(file, format!("{:#}\n", json!({"reminders": list})));
        write(&new).and_then(|_| std::fs::rename(&new, file)).map_err(|e| format!("{}: {e}", file.display()))
    }

    /// Changes them, unless that cannot be saved.
    fn change(&mut self, how: impl FnOnce(&mut Vec<Reminder>)) -> Result<(), String> {
        let before = self.list.clone();
        how(&mut self.list);
        self.list.sort_by_key(|r| r.at);
        self.save().inspect_err(|_| self.list = before)
    }

    fn add(&mut self, new: Reminder) -> Result<(), String> {
        self.change(|list| list.push(new.clone()))?;
        self.last = Some(new);
        Ok(())
    }

    /// What to say. The error is for the log.
    pub fn timer(&mut self, seconds: i64, label: &str, now: i64) -> Result<String, String> {
        if seconds == 0 {
            return Ok("De quanto tempo é o timer?".into());
        }
        if seconds > LONGEST {
            return Ok("É tempo demais para um timer. Posso criar um lembrete, com o dia e a hora.".into());
        }
        let new = Reminder { at: now + seconds, text: tidy(label), timer: Some(seconds) };
        let said = format!("{}, valendo.", capital(&new.name()));
        self.add(new).map(|_| said)
    }

    pub fn reminder(&mut self, text: &str, hour: &str, day: &str, now: i64) -> Result<String, String> {
        let text = tidy(text);
        if text.is_empty() {
            return Ok("Do que você quer que eu lembre?".into());
        }
        let Some((h, m)) = time::hour(hour) else { return Ok("A que horas é o lembrete?".into()) };
        let (today, ..) = time::local(now);
        let said = plain(day);
        if said.split(' ').any(|w| ["todo", "toda", "todos", "todas", "cada"].contains(&w)) {
            return Ok("Ainda não sei repetir um lembrete. Posso criar um só, para um dia.".into());
        }
        let at = if said.is_empty() {
            // with no day, it is the next time that it is that hour
            let at = time::instant(today, h, m);
            if at > now { at } else { time::instant(Day(today.0 + 1), h, m) }
        } else {
            let Some(day) = Day::read(day, today) else { return Ok(format!("Não sei que dia é \"{}\".", day.trim())) };
            time::instant(day, h, m)
        };
        if at <= now {
            return Ok("Essa hora já passou. Para quando é o lembrete?".into());
        }
        self.add(Reminder { at, text: text.clone(), timer: None })
            .map(|_| format!("Combinado, aviso {}: {text}.", time::when(at, now)))
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// Each with its number, by which it can be canceled.
    pub fn say(&self, now: i64) -> String {
        match &self.list[..] {
            [] => "Nenhum lembrete nem timer.".into(),
            [one] => format!("Só um: {}.", one.with_time(now)),
            _ => self.some(&(0..self.list.len()).collect::<Vec<_>>(), now),
        }
    }

    pub fn some(&self, which: &[usize], now: i64) -> String {
        let each = which.iter().map(|i| format!("{}: {}", i + 1, self.list[*i].with_time(now)));
        each.collect::<Vec<_>>().join("; ") + "."
    }

    /// By its number, by what it is ("timer", "lembrete") or by what it is about.
    pub fn find(&self, said: &str) -> Which {
        const SMALL: [&str; 24] = [
            "o", "a", "os", "as", "de", "do", "da", "dos", "das", "pro", "pra", "pros", "pras", "para", "um", "uma", "meu",
            "meus", "e", "em", "no", "na", "numero", "que",
        ];
        let said = plain(said);
        let words: Vec<&str> = said.split_whitespace().filter(|w| !SMALL.contains(w)).collect();
        let kind = |w: &str| ["timer", "timers", "alarme", "alarmes", "temporizador", "lembrete", "lembretes"].contains(&w);
        let all = words.iter().any(|w| ["todos", "todas", "tudo"].contains(w));
        // of only one kind, if it was said
        let timers = words.iter().any(|w| w.starts_with("timer") || w.starts_with("temporiz"));
        let others = words.iter().any(|w| w.starts_with("lembrete"));
        let of_kind = |r: &Reminder| timers == others || r.timer.is_some() == timers;
        let mut found: Vec<usize> = (0..self.list.len()).filter(|i| of_kind(&self.list[*i])).collect();
        let words: Vec<&str> = words.into_iter().filter(|w| !kind(w) && !["todos", "todas", "tudo"].contains(w)).collect();
        if let ([word], false) = (&words[..], all) {
            const PLACES: [&str; 10] =
                ["primeiro", "segundo", "terceiro", "quarto", "quinto", "sexto", "setimo", "oitavo", "nono", "decimo"];
            let place = PLACES.iter().position(|p| p == word).or_else(|| (number(word)? as usize).checked_sub(1));
            // "o de vinte" is about how long it is
            if let Some(i) = place.filter(|i| *i < found.len()) {
                return Which::One(found[i]);
            }
            if ["ultimo", "este", "esse"].contains(word)
                && let Some(i) = self.list.iter().position(|r| Some(r) == self.last.as_ref())
            {
                return Which::One(i);
            }
        }
        if !words.is_empty() {
            let digits = |w: &str| number(w).map_or(w.to_string(), |n| n.to_string());
            let words: Vec<String> = words.iter().map(|w| digits(w)).collect();
            let score = |i: &usize| {
                let name = plain(&self.list[*i].name());
                let name: Vec<String> = name.split(' ').map(digits).collect();
                words.iter().filter(|w| name.contains(w)).count()
            };
            let best = found.iter().map(score).max().unwrap_or(0);
            found.retain(|i| best > 0 && score(i) == best);
        }
        match found[..] {
            [] => Which::None,
            [one] => Which::One(one),
            _ if all && found.len() == self.list.len() => Which::All,
            _ => Which::Some(found),
        }
    }

    /// What was canceled, for it to be possible to set it again.
    pub fn cancel(&mut self, i: usize, now: i64) -> Result<String, String> {
        let gone = self.list[i].clone();
        self.change(|list| drop(list.remove(i)))?;
        Ok(format!("Cancelado: {}.", if gone.timer.is_some() { gone.name() } else { gone.with_time(now) }))
    }

    pub fn clear(&mut self) -> Result<(), String> {
        self.change(Vec::clear)
    }

    /// Those whose time has come, which are not here anymore.
    pub fn due(&mut self, now: i64) -> Vec<Reminder> {
        let n = self.list.partition_point(|r| r.at <= now);
        let due: Vec<Reminder> = self.list.drain(..n).collect();
        // if it cannot be saved it comes again when Luna opens, which is better than never
        if let (true, Err(e)) = (n > 0, self.save()) {
            note!("{} {e}", process::now());
        }
        due
    }
}

fn read(bytes: &[u8]) -> Option<Vec<Reminder>> {
    let v: Value = serde_json::from_slice(bytes).ok()?;
    let one = |r: &Value| {
        let (at, text) = (r["at"].as_i64()?, r["text"].as_str()?.to_string());
        Some(Reminder { at, text, timer: r["timer"].as_i64() })
    };
    let mut list = v["reminders"].as_array()?.iter().map(one).collect::<Option<Vec<_>>>()?;
    list.sort_by_key(|r| r.at);
    Some(list)
}

/// In one line, with no end: it goes in the middle of a sentence.
fn tidy(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    text.trim_end_matches(['.', ',', ';', ':', '!']).chars().take(200).collect()
}

pub fn capital(text: &str) -> String {
    let mut letters = text.chars();
    letters.next().map(|c| c.to_uppercase().to_string()).unwrap_or_default() + letters.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-12-25 at 14:00, a Friday.
    fn friday() -> i64 {
        time::instant(Day::new(2026, 12, 25).unwrap(), 14, 0)
    }

    fn some() -> Reminders {
        let (mut r, now) = (Reminders::default(), friday());
        r.timer(20 * 60, "", now).unwrap();
        r.timer(40 * 60, "bolo", now).unwrap();
        r.reminder("ligar pro dentista", "09:00", "amanhã", now).unwrap();
        r.reminder("ir ao mercado", "10:00", "sábado", now).unwrap();
        r
    }

    #[test]
    fn setting_them() {
        let (mut r, now) = (Reminders::default(), friday());
        assert_eq!(r.timer(600, "", now).unwrap(), "Timer de 10 minutos, valendo.");
        assert_eq!(r.timer(480, "macarrão", now).unwrap(), "Timer de 8 minutos (macarrão), valendo.");
        for (text, hour, day, said) in [
            ("tirar o lixo.", "20:00", "", "Combinado, aviso hoje, às 20h: tirar o lixo."),
            ("acordar", "07:00", "", "Combinado, aviso amanhã, às 7h: acordar."),
            ("reunião", "15:00", "terça", "Combinado, aviso terça-feira, 29 de dezembro, às 15h: reunião."),
        ] {
            assert_eq!(r.reminder(text, hour, day, now).unwrap(), said);
        }
        let n = r.len();
        for (text, hour, day) in
            [("", "20:00", ""), ("x", "cedo", ""), ("x", "9:00", "hoje"), ("x", "9:00", "todo dia"), ("x", "9:00", "dia 40")]
        {
            r.reminder(text, hour, day, now).unwrap();
        }
        r.timer(0, "", now).unwrap();
        r.timer(LONGEST + 1, "", now).unwrap();
        assert_eq!((n, r.len()), (5, 5));
    }

    #[test]
    fn which_one() {
        let r = some();
        let now = friday();
        assert_eq!(
            r.say(now),
            "1: timer de 20 minutos, faltam 20 minutos; 2: timer de 40 minutos (bolo), faltam 40 minutos; \
             3: ligar pro dentista, amanhã, às 9h; 4: ir ao mercado, amanhã, às 10h."
        );
        for (said, which) in [
            ("dentista", Which::One(2)),
            ("o lembrete do dentista", Which::One(2)),
            ("2", Which::One(1)),
            ("o terceiro", Which::One(2)),
            ("o segundo lembrete", Which::One(3)),
            ("timer de vinte minutos", Which::One(0)),
            ("o de 40", Which::One(1)),
            ("timer do bolo", Which::One(1)),
            ("último", Which::One(3)),
            ("timer", Which::Some(vec![0, 1])),
            ("todos", Which::All),
            ("todos os timers", Which::Some(vec![0, 1])),
            ("aniversário", Which::None),
        ] {
            assert_eq!(r.find(said), which, "{said}");
        }
        assert_eq!(Reminders::default().find("todos"), Which::None);
    }

    #[test]
    fn they_outlive_the_program() {
        let folder = std::env::temp_dir().join(format!("luna_reminders_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("reminders.json");
        let now = friday();
        let mut r = Reminders::open(file.clone());
        r.timer(60, "chá", now).unwrap();
        r.reminder("ligar pro dentista", "09:00", "amanhã", now).unwrap();
        assert_eq!(r.cancel(1, now).unwrap(), "Cancelado: ligar pro dentista, amanhã, às 9h.");
        r.reminder("comprar pão", "18:00", "", now).unwrap();
        drop(r);
        let mut r = Reminders::open(file.clone());
        assert_eq!((r.len(), r.due(now + 59).len()), (2, 0));
        let due = r.due(now + 60);
        assert_eq!(due.iter().map(|d| d.alarm(false, now + 60)).collect::<Vec<_>>(), ["Acabou o timer de 1 minuto (chá)."]);
        // it does not come again
        let mut r = Reminders::open(file.clone());
        let due = r.due(now + 24 * 60 * 60);
        assert_eq!(due[0].alarm(true, now + 24 * 60 * 60), "Este lembrete era para ontem, às 18h: comprar pão.");
        // what cannot be read is kept, and what cannot be written is not said to be there
        std::fs::write(&file, "{").unwrap();
        assert_eq!(Reminders::open(file.clone()).len(), 0);
        assert_eq!(std::fs::read_to_string(folder.join("reminders.json.broken")).unwrap(), "{");
        let mut r = Reminders::open(folder.join("no such folder").join("reminders.json"));
        assert!(r.timer(60, "", now).is_err() && r.len() == 0);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
