//! What the user told Luna to remember: one text file for each subject, in memory/, with one fact in each line, in the words
//! of the user. They may be read and changed in any editor. `luna_brain` and `Luna` change them, so each one reads what the
//! other wrote, and only one at a time writes. The rules of what may be kept are here, and not in the model.

use std::path::{Path, PathBuf};
use std::ptr::null;
use std::sync::LazyLock;
use std::time::SystemTime;

use regex::Regex;
use serde_json::{Map, Value};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_ABANDONED, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::{CreateMutexW, ReleaseMutex, WaitForSingleObject};

use crate::text::{capital, plain};
use crate::{note, process, settings};

/// Letters of a fact.
const LONGEST: usize = 200;
/// Before the version that a fact corrected, in the line after it.
const BEFORE: &str = "antes: ";

/// Name, for the model and the log; the file, and how it is said.
pub const SUBJECTS: [(&str, &str, &str); 5] = [
    ("user", "voce", "você"),
    ("people", "pessoas", "pessoas"),
    ("tastes", "gostos", "gostos"),
    ("routine", "rotina", "rotina"),
    ("projects", "projetos", "projetos"),
];

/// The kinds that have a choice in the settings, and how they are said.
pub const KINDS: [(&str, &str); 7] = [
    ("password", "senhas e códigos"),
    ("document", "documentos"),
    ("bank", "cartões e contas de banco"),
    ("health", "saúde"),
    ("money", "dinheiro"),
    ("address", "endereço e telefone"),
    ("others", "outras pessoas"),
];

/// From the most careful to the least.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum May {
    Never,
    Ask,
    Mark,
    Keep,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Fact {
    /// Of SUBJECTS.
    pub subject: usize,
    /// Of KINDS, if it is one that is marked as sensitive.
    pub mark: Option<usize>,
    /// "2026-12-26", or nothing if the user wrote the line.
    pub day: String,
    pub text: String,
    /// The last day in which it is true, or nothing if it has no end.
    pub until: String,
    /// What it corrected, for that to be undone. Only one: that one has none.
    pub before: Option<Box<Fact>>,
}

impl Fact {
    fn words(&self) -> String {
        let mark = self.mark.map(|k| format!("[{}] ", KINDS[k].1)).unwrap_or_default();
        let day = if self.day.is_empty() { String::new() } else { format!("{} ", self.day) };
        let until = if self.until.is_empty() { String::new() } else { format!("(até {}) ", self.until) };
        format!("{day}{mark}{until}{}\r\n", self.text)
    }

    pub fn line(&self) -> String {
        let before = self.before.as_ref().map(|b| format!("  {BEFORE}{}", b.words())).unwrap_or_default();
        format!("- {}{before}", self.words())
    }

    fn read(subject: usize, line: &str) -> Option<Fact> {
        static LINE: LazyLock<Regex> = LazyLock::new(|| {
            let day = r"\d{4}-\d\d-\d\d";
            Regex::new(&format!(r"^(?:-\s+)?(?:({day})\s+)?(?:\[([^\]]*)\]\s*)?(?:\(até ({day})\)\s*)?(.+)$")).unwrap()
        });
        let c = LINE.captures(line.trim())?;
        let part = |i| c.get(i).map_or("", |m| m.as_str());
        let mark = KINDS.iter().position(|k| plain(k.1) == plain(part(2)));
        Some(Fact { subject, mark, day: part(1).into(), text: part(4).trim().into(), until: part(3).into(), before: None })
    }

    /// Those of a file.
    fn all(subject: usize, text: &str) -> Vec<Fact> {
        let mut out: Vec<Fact> = Vec::new();
        for line in text.trim_start_matches('\u{feff}').lines() {
            match (line.trim().strip_prefix(BEFORE), out.last_mut()) {
                (Some(before), Some(last)) => last.before = Fact::read(subject, before).map(Box::new),
                _ => out.extend(Fact::read(subject, line)),
            }
        }
        out
    }

    /// Whether it is still true. The days are compared as they are written.
    fn lasts(&self, today: &str) -> bool {
        self.until.is_empty() || self.until.as_str() >= today
    }

    /// The name in KINDS of what it is marked as.
    pub fn kind(&self) -> &'static str {
        self.mark.map_or("", |k| KINDS[k].0)
    }

    /// Whether it is of this kind, marked or not.
    pub fn is_of(&self, kind: usize) -> bool {
        self.mark == Some(kind) || is_of(kind, &self.text)
    }

    /// In the place of `old`, which stays with it.
    pub fn correcting(mut self, old: &Fact, rules: &Rules) -> Fact {
        self.before = rules.allows(old).then(|| Box::new(Fact { before: None, subject: self.subject, ..old.clone() }));
        self
    }

    /// What it corrected, which may be undone too.
    pub fn undone(&self, rules: &Rules) -> Option<Fact> {
        let before = self.before.as_ref().filter(|b| rules.allows(b))?;
        Some(Fact::clone(before).correcting(self, rules))
    }
}

/// What the settings say.
#[derive(Clone, Debug)]
pub struct Rules {
    /// Off, nothing is used nor kept.
    pub on: bool,
    may: [May; KINDS.len()],
    blocked: Vec<String>,
    /// What was not asked for is kept too, if it matters.
    pub alone: bool,
    /// What is said with no "ei luna" counts too.
    pub follow_up: bool,
}

impl Rules {
    pub fn read(saved: &Map<String, Value>) -> Rules {
        let may = KINDS.map(|(kind, _)| match settings::value(saved, &format!("memory-{kind}")).as_str() {
            Some("keep") => May::Keep,
            Some("mark") => May::Mark,
            Some("ask") => May::Ask,
            _ => May::Never,
        });
        let blocked = settings::value(saved, "memory-blocked");
        let blocked = blocked.as_str().unwrap_or_default().split('|').map(plain).filter(|w| !w.is_empty()).collect();
        Rules {
            on: settings::value(saved, "memory") == true,
            may,
            blocked,
            alone: settings::value(saved, "memory-alone") == true,
            follow_up: settings::value(saved, "memory-follow-up") == true,
        }
    }

    /// The most careful of what its kinds ask for, and which one that was. `around`: what the user said about it, for the
    /// model may take out the word that tells what it is. `kind`: what the model says.
    pub fn judge(&self, fact: &str, around: &[String], kind: &str) -> (May, Option<usize>, bool) {
        let said: Vec<&str> = std::iter::once(fact).chain(around.iter().map(String::as_str)).collect();
        let has = |b: &String| said.iter().any(|t| format!(" {} ", plain(t)).contains(&format!(" {b} ")));
        if self.blocked.iter().any(has) {
            return (May::Never, None, true);
        }
        let of = |i: &usize| KINDS[*i].0 == kind || said.iter().any(|t| is_of(*i, t));
        let strict = (0..KINDS.len()).filter(of).min_by_key(|i| self.may[*i]);
        (strict.map_or(May::Keep, |i| self.may[i]), strict, false)
    }

    /// Whether this fact may be there. What the user chose to leave there when that changed goes on, but is not written again
    /// by something else.
    pub fn allows(&self, fact: &Fact) -> bool {
        self.judge(&fact.text, &[], fact.kind()).0 != May::Never
    }
}

/// Whether a text looks like one of KINDS. It does not find everything: a password with no such word near it passes.
pub fn is_of(kind: usize, text: &str) -> bool {
    static WORDS: LazyLock<[Regex; KINDS.len()]> = LazyLock::new(|| {
        let words = [
            "senhas?|pin|puk|token|palavra passe|frase secreta|contrassenha|codigo (de|do|da) (acesso|seguranca|verificacao|\
             desbloqueio|porta|portao|alarme|cofre|celular|autenticacao)",
            "cpf|rg|cnh|cnpj|pis|passaporte|((carteira|numero) d[ae]|minha) identidade|titulo de eleitor|certidao|carteira de (motorista|trabalho)",
            "cartao (de )?(credito|debito)|numero do (meu )?cartao|cvv|conta (corrente|poupanca|bancaria|do banco|no banco)|\
             agencia [0-9]+|chave pix|iban",
            "alergi[a-z]+|diabet[a-z]+|remedios?|medicamentos?|doencas?|depressao|ansiedade|cancer|cirurgia|gravida|pressao alta|\
             asma|terapia|psicolog[a-z]+|psiquiatr[a-z]+|diagnostic[a-z]+|hiv|epilepsia|tdah|autis[a-z]+",
            "salario|dividas?|devo [0-9]+|ganho [0-9]+|emprestimo|financiamento|investimentos?|renda|poupanca|[0-9]+ (mil )?reais",
            "endereco|cep|telefone|celular e [0-9]+|moro (na|no) (rua|avenida|travessa|alameda|numero)|(rua|avenida|travessa|\
             alameda) [a-z0-9]+",
            // what is of somebody else is not in the words: the model says
            "[^a-z0-9 %]",
        ];
        words.map(|w| Regex::new(&format!("\\b({w})\\b")).unwrap())
    });
    // with what separates the numbers: "123.456.789-09"
    static NUMBERS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d(?:[ .\-/]?\d)+").unwrap());
    static CEP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b\d{5}-\d{3}\b").unwrap());
    let numbers = || NUMBERS.find_iter(text).map(|m| digits(m.as_str()));
    WORDS[kind].is_match(&plain(text))
        || match KINDS[kind].0 {
            "document" => numbers().any(|n| is_cpf(&n)),
            "bank" => numbers().any(|n| (13..=19).contains(&n.len()) && is_card(&n)),
            // a telephone, with the code of its city or not
            "address" => CEP.is_match(text) || numbers().any(|n| (9..=11).contains(&n.len()) && !is_cpf(&n)),
            _ => false,
        }
}

pub fn digits(text: &str) -> Vec<u8> {
    text.bytes().filter(u8::is_ascii_digit).collect()
}

fn is_cpf(digits: &[u8]) -> bool {
    let digit = |upto: usize| {
        let sum: usize = digits[..upto].iter().enumerate().map(|(i, d)| (upto + 1 - i) * usize::from(d - b'0')).sum();
        (sum * 10 % 11 % 10) as u8 + b'0'
    };
    digits.len() == 11 && digits.iter().any(|d| *d != digits[0]) && digits[9] == digit(9) && digits[10] == digit(10)
}

/// The sum that every card number obeys.
fn is_card(digits: &[u8]) -> bool {
    let each = digits.iter().rev().enumerate().map(|(i, d)| match (i % 2, u32::from(d - b'0')) {
        (0, d) => d,
        (_, d) => d * 2 / 10 + d * 2 % 10,
    });
    each.sum::<u32>() % 10 == 0
}

/// Only one program at a time changes the files.
struct Alone(HANDLE);

impl Alone {
    fn new() -> Result<Alone, String> {
        let name: Vec<u16> = "Local\\LunaMemory\0".encode_utf16().collect();
        unsafe {
            let mutex = CreateMutexW(null(), 0, name.as_ptr());
            // one that fell while writing leaves whole files
            if matches!(WaitForSingleObject(mutex, 3_000), WAIT_OBJECT_0 | WAIT_ABANDONED) {
                return Ok(Alone(mutex));
            }
            CloseHandle(mutex);
        }
        Err("the memory is being changed by another program".into())
    }
}

impl Drop for Alone {
    fn drop(&mut self) {
        unsafe {
            ReleaseMutex(self.0);
            CloseHandle(self.0);
        }
    }
}

/// When a file changed and its size, or none if it is not there.
pub type Seen = Option<(SystemTime, u64)>;

pub fn seen(file: &Path) -> Seen {
    let data = std::fs::metadata(file).ok()?;
    Some((data.modified().ok()?, data.len()))
}

/// The facts, as they are in the files.
pub struct Store {
    facts: Vec<Fact>,
    /// None: only here.
    folder: Option<PathBuf>,
    /// None: they could not be read.
    seen: Option<[Seen; SUBJECTS.len()]>,
}

impl Store {
    pub fn open(folder: Option<PathBuf>) -> Store {
        let mut store = Store { facts: Vec::new(), folder, seen: None };
        if let Err(e) = store.refresh() {
            note!("{} {e}", process::now());
        }
        store
    }

    pub fn facts(&self) -> &[Fact] {
        &self.facts
    }

    fn file(folder: &Path, subject: usize) -> PathBuf {
        folder.join(format!("{}.txt", SUBJECTS[subject].1))
    }

    fn look(folder: &Path) -> [Seen; SUBJECTS.len()] {
        std::array::from_fn(|i| seen(&Store::file(folder, i)))
    }

    /// Reads them again if they changed, and whether what they say did.
    pub fn refresh(&mut self) -> Result<bool, String> {
        let Some(folder) = &self.folder else { return Ok(false) };
        // before reading: what changes meanwhile is read the next time
        let now = Store::look(folder);
        if self.seen == Some(now) {
            return Ok(false);
        }
        let mut facts = Vec::new();
        for i in 0..SUBJECTS.len() {
            let file = Store::file(folder, i);
            let bytes = match std::fs::read(&file) {
                Ok(bytes) => bytes,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                // not as if it was empty: the next change would write over it
                Err(e) => return Err(format!("read {}: {e}", file.display())),
            };
            match String::from_utf8(bytes) {
                Ok(text) => facts.extend(Fact::all(i, &text)),
                Err(_) => {
                    let kept = file.with_extension("txt.broken");
                    note!("{} {} is not in UTF-8: it is now {}", process::now(), file.display(), kept.display());
                    std::fs::rename(&file, &kept).map_err(|e| format!("{}: {e}", file.display()))?;
                }
            }
        }
        self.seen = Some(now);
        // the order between the files means nothing
        let order = |facts: &[Fact]| (0..SUBJECTS.len()).flat_map(|s| of(facts, s)).cloned().collect::<Vec<_>>();
        let changed = order(&self.facts) != facts;
        if changed {
            self.facts = facts;
        }
        Ok(changed)
    }

    /// All of a file or nothing, as with the reminders.
    fn save(&self, subject: usize) -> Result<(), String> {
        let Some(folder) = &self.folder else { return Ok(()) };
        let file = Store::file(folder, subject);
        let text: String = of(&self.facts, subject).map(Fact::line).collect();
        let new = file.with_extension("txt.new");
        let write = || {
            if text.is_empty() {
                return if file.exists() { std::fs::remove_file(&file) } else { Ok(()) };
            }
            std::fs::create_dir_all(folder)?;
            std::fs::write(&new, &text)?;
            std::fs::rename(&new, &file)
        };
        write().map_err(|e| format!("{}: {e}", file.display()))
    }

    /// Changes them as they are now, which may not be as they were last seen, unless that cannot be saved.
    pub fn change<T>(&mut self, how: impl FnOnce(&mut Vec<Fact>) -> T) -> Result<T, String> {
        let _alone = Alone::new()?;
        self.refresh()?;
        let before = self.facts.clone();
        let out = how(&mut self.facts);
        let subjects: Vec<usize> = (0..SUBJECTS.len()).filter(|s| !of(&before, *s).eq(of(&self.facts, *s))).collect();
        let done = subjects.iter().try_for_each(|s| self.save(*s));
        if done.is_err() {
            self.facts = before;
            // those that were already written
            subjects.iter().for_each(|s| drop(self.save(*s)));
        }
        self.seen = self.folder.as_deref().map(Store::look);
        done.map(|_| out)
    }

    /// Without what is over. What it had corrected is true again: "estou em outra cidade até sexta".
    pub fn expire(&mut self, today: &str) -> Result<(), String> {
        if self.facts.iter().all(|f| f.lasts(today)) {
            return Ok(());
        }
        self.change(|facts| {
            let left = std::mem::take(facts).into_iter().filter_map(|f| {
                let lasts = |f: &Fact| f.lasts(today);
                if lasts(&f) { Some(f) } else { f.before.map(|b| *b).filter(lasts) }
            });
            *facts = left.collect();
        })
    }

    /// `new` in the place of `old`, or None to forget it. False: it is not there anymore.
    pub fn replace(&mut self, old: &Fact, new: Option<Fact>) -> Result<bool, String> {
        self.change(|facts| {
            let Some(i) = facts.iter().position(|f| f == old) else { return false };
            facts.remove(i);
            facts.extend(new);
            true
        })
    }
}

fn of(facts: &[Fact], subject: usize) -> impl Iterator<Item = &Fact> {
    facts.iter().filter(move |f| f.subject == subject)
}

/// In one line, and with nothing that the file would read as something else.
pub fn tidy(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ").replace(['"', '[', ']'], "");
    let text = text.trim_start_matches(['-', ' ']).trim_end_matches(['.', ',', ';', ':', '!', ' ']);
    capital(&text.chars().take(LONGEST).collect::<String>())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact(text: &str) -> Fact {
        Fact { subject: 0, mark: None, day: "2026-12-26".into(), text: text.into(), until: String::new(), before: None }
    }

    /// As the brain and the window do.
    #[test]
    fn two_programs_change_them() {
        let folder = std::env::temp_dir().join(format!("luna_two_{}", std::process::id()));
        let open = || Store::open(Some(folder.clone()));
        let (mut one, mut other) = (open(), open());
        one.change(|f| f.push(fact("Toco violão"))).unwrap();
        assert!(!one.refresh().unwrap() && other.refresh().unwrap() && other.facts() == one.facts());
        // each with what it saw last
        one.change(|f| f.push(fact("Gosto de samba"))).unwrap();
        other.change(|f| f.push(fact("Moro longe"))).unwrap();
        assert!(one.refresh().unwrap() && one.facts().len() == 3 && open().facts() == one.facts());
        assert!(other.replace(&fact("Gosto de samba"), None).unwrap());
        assert!(!one.replace(&fact("Gosto de samba"), Some(fact("Gosto de choro"))).unwrap());
        assert_eq!(one.facts().len(), 2);
        std::thread::scope(|s| {
            for t in 0..4 {
                s.spawn(move || {
                    let mut store = open();
                    (0..10).for_each(|i| store.change(|f| f.push(fact(&format!("Algo {t} {i}")))).unwrap());
                });
            }
        });
        assert_eq!(open().facts().len(), 42);
        one.change(Vec::clear).unwrap();
        assert!(other.refresh().unwrap() && other.facts().is_empty() && !folder.join("voce.txt").exists());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn what_is_over() {
        let until = |text: &str, day: &str| Fact { until: day.into(), ..fact(text) };
        let trip = until("Estou em Rio Claro", "2027-01-10");
        assert_eq!(Fact::all(0, &trip.line()), std::slice::from_ref(&trip));
        assert_eq!(trip.line(), "- 2026-12-26 (até 2027-01-10) Estou em Rio Claro\r\n");
        let rules = Rules::read(&Map::new());
        let home = fact("Estou em Vila Imaginária");
        let mut store = Store::open(None);
        let all = [trip.correcting(&home, &rules), until("Tenho prova de violão", "2027-01-10"), fact("Gosto de samba")];
        store.change(|f| f.extend(all.clone())).unwrap();
        store.expire("2027-01-10").unwrap();
        assert_eq!(store.facts(), all);
        store.expire("2027-01-11").unwrap();
        assert_eq!(store.facts(), [home, fact("Gosto de samba")]);
    }

    #[test]
    fn what_was_corrected_stays_with_it() {
        let rules = Rules::read(&Map::new());
        let old = Fact { mark: Some(3), ..fact("Tenho alergia a amendoim") };
        let new = Fact { mark: Some(3), ..fact("Tenho alergia a camarão") }.correcting(&old, &rules);
        let text = "- 2026-12-26 [saúde] Tenho alergia a camarão\r\n  antes: 2026-12-26 [saúde] Tenho alergia a amendoim\r\n";
        assert_eq!(new.line(), text);
        assert_eq!(Fact::all(0, text), std::slice::from_ref(&new));
        let undone = new.undone(&rules).unwrap();
        assert_eq!((undone.text.as_str(), undone.undone(&rules).as_ref()), ("Tenho alergia a amendoim", Some(&new)));
        // what may not be there does not come back
        let never = Rules::read(serde_json::json!({"memory-blocked": "amendoim"}).as_object().unwrap());
        assert!(new.undone(&never).is_none() && fact("Outra").correcting(&old, &never).before.is_none());
    }
}
