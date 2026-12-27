//! What the user told Luna to remember: one text file for each subject, in memory/, with one fact in each line, in the words
//! of the user. They may be read and changed in any editor. The rules of what may be kept are here, and not in the model.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use luna_common::settings;
use luna_common::{note, process};
use regex::Regex;
use serde_json::{Map, Value};

use super::day::Day;
use super::reminders::capital;
use crate::shortcut::{number, plain};

/// Letters of what is always told to the model: some 450 tokens, of the thousand that nothing else uses.
const ALWAYS: usize = 1500;
/// And of what a question brings with it.
const ABOUT: usize = 600;
const RECALLED: usize = 1500;
/// Letters of a fact.
const LONGEST: usize = 200;
/// "Esquece isso" is about the last one for this long.
const RECENT: Duration = Duration::from_secs(10 * 60);

/// How it says that it forgot something.
pub const FORGOT: &str = "Esqueci:";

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

/// What the model is told that the kind of "others" is: with that name, it was used for all that is none of the others.
pub const ANOTHER: &str = "another_person";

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
    subject: usize,
    /// Of KINDS, if it is one that is marked as sensitive.
    mark: Option<usize>,
    /// "2026-12-26", or nothing if the user wrote the line.
    day: String,
    pub text: String,
}

impl Fact {
    fn line(&self) -> String {
        let mark = self.mark.map(|k| format!("[{}] ", KINDS[k].1)).unwrap_or_default();
        let day = if self.day.is_empty() { String::new() } else { format!("{} ", self.day) };
        format!("- {day}{mark}{}\r\n", self.text)
    }

    fn read(subject: usize, line: &str) -> Option<Fact> {
        static LINE: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"^(?:-\s+)?(?:(\d{4}-\d\d-\d\d)\s+)?(?:\[([^\]]*)\]\s*)?(.+)$").unwrap());
        let c = LINE.captures(line.trim())?;
        let part = |i| c.get(i).map_or("", |m| m.as_str());
        let mark = KINDS.iter().position(|k| plain(k.1) == plain(part(2)));
        Some(Fact { subject, mark, day: part(1).into(), text: part(3).trim().into() })
    }
}

/// What the settings say.
#[derive(Clone, Debug)]
pub struct Rules {
    may: [May; KINDS.len()],
    blocked: Vec<String>,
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
        Rules { may, blocked, follow_up: settings::value(saved, "memory-follow-up") == true }
    }

    /// The most careful of what its kinds ask for, and which one that was. `around`: what the user said about it, for the
    /// model may take out the word that tells what it is. `kind`: what the model says.
    fn judge(&self, fact: &str, around: &[String], kind: &str) -> (May, Option<usize>, bool) {
        let said: Vec<&str> = std::iter::once(fact).chain(around.iter().map(String::as_str)).collect();
        let has = |b: &String| said.iter().any(|t| format!(" {} ", plain(t)).contains(&format!(" {b} ")));
        if self.blocked.iter().any(has) {
            return (May::Never, None, true);
        }
        let of = |i: &usize| KINDS[*i].0 == kind || said.iter().any(|t| is_of(*i, t));
        let strict = (0..KINDS.len()).filter(of).min_by_key(|i| self.may[*i]);
        (strict.map_or(May::Keep, |i| self.may[i]), strict, false)
    }
}

/// Whether a text looks like one of KINDS. It does not find everything: a password with no such word near it passes.
fn is_of(kind: usize, text: &str) -> bool {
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

fn digits(text: &str) -> Vec<u8> {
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

/// What to do with a fact that somebody asked to keep.
#[derive(Debug, PartialEq)]
pub enum Verdict {
    Keep(Fact),
    Ask(Fact),
    /// What to say.
    No(String),
}

#[derive(Debug, PartialEq)]
pub enum Which {
    None,
    One(usize),
    Some(Vec<usize>),
    All,
}

pub struct Memory {
    facts: Vec<Fact>,
    rules: Rules,
    /// The text of the last one that was kept, what it corrected, and when.
    last: Option<(String, Option<Fact>, Instant)>,
    /// None: only here.
    folder: Option<PathBuf>,
}

impl Memory {
    pub fn open(folder: Option<PathBuf>, rules: Rules) -> Memory {
        let mut facts = Vec::new();
        for (i, (_, file, _)) in SUBJECTS.iter().enumerate() {
            let Some(file) = folder.as_ref().map(|f| f.join(format!("{file}.txt"))) else { break };
            let Ok(bytes) = std::fs::read(&file) else { continue };
            match String::from_utf8(bytes) {
                Ok(text) => facts.extend(text.trim_start_matches('\u{feff}').lines().filter_map(|l| Fact::read(i, l))),
                Err(_) => {
                    // the next change would write over it
                    let kept = file.with_extension("txt.broken");
                    note!("{} {} is not in UTF-8: it is now {}", process::now(), file.display(), kept.display());
                    let _ = std::fs::rename(&file, kept);
                }
            }
        }
        Memory { facts, rules, last: None, folder }
    }

    /// For the cases of `brain_bench/`: the subject, the kind and the fact in each line, and nothing on the disk.
    pub fn invented(lines: &str) -> Memory {
        let mut memory = Memory::open(None, Rules::read(&Map::new()));
        for line in lines.lines() {
            let mut parts = line.splitn(3, '\t');
            let mut part = || parts.next().unwrap_or_default();
            let (subject, kind, text) = (part(), part(), part());
            if let Verdict::Keep(fact) = memory.judge(text, subject, kind, &[], Day(0)) {
                memory.facts.push(fact);
            }
        }
        memory
    }

    /// All of a file or nothing, as with the reminders.
    fn save(&self, subject: usize) -> Result<(), String> {
        let Some(folder) = &self.folder else { return Ok(()) };
        let file = folder.join(format!("{}.txt", SUBJECTS[subject].1));
        let text: String = self.facts.iter().filter(|f| f.subject == subject).map(Fact::line).collect();
        let new = file.with_extension("txt.new");
        let write = |file: &Path| {
            if text.is_empty() {
                return if file.exists() { std::fs::remove_file(file) } else { Ok(()) };
            }
            std::fs::create_dir_all(folder)?;
            std::fs::write(&new, &text)?;
            std::fs::rename(&new, file)
        };
        write(&file).map_err(|e| format!("{}: {e}", file.display()))
    }

    /// Changes them, unless that cannot be saved.
    fn change(&mut self, subjects: &[usize], how: impl FnOnce(&mut Vec<Fact>)) -> Result<(), String> {
        let before = self.facts.clone();
        how(&mut self.facts);
        let done = subjects.iter().try_for_each(|s| self.save(*s));
        done.inspect_err(|_| {
            self.facts = before;
            // those that were already written
            subjects.iter().for_each(|s| drop(self.save(*s)));
        })
    }

    pub fn follow_up(&self) -> bool {
        self.rules.follow_up
    }

    /// `around`: what the user said lately, the last one first. `today`: for its date.
    pub fn judge(&self, text: &str, subject: &str, kind: &str, around: &[String], today: Day) -> Verdict {
        // a model may change one for the other: "tastes" as the kind
        let said = [subject, kind];
        let kind = said.into_iter().rev().find(|s| KINDS.iter().any(|k| k.0 == *s) || *s == ANOTHER).unwrap_or_default();
        let kind = if kind == ANOTHER { "others" } else { kind };
        let subject = SUBJECTS.iter().position(|s| said.contains(&s.0) && s.0 != "user").unwrap_or(0);
        let text = tidy(text);
        if text.is_empty() {
            return Verdict::No("O que você quer que eu guarde?".into());
        }
        if self.facts.iter().any(|f| plain(&f.text) == plain(&text)) {
            return Verdict::No("Isso eu já tinha guardado.".into());
        }
        let words = words(&text);
        let number = digits(&text);
        let near = |t: &&String| {
            let is_in = number.len() >= 3 && digits(t).windows(number.len()).any(|w| w == number);
            is_in || self::words(t).iter().any(|w| words.iter().any(|o| same(w, o)))
        };
        // what was just said always has to do with it
        let around: Vec<String> = around.iter().take(1).chain(around.iter().skip(1).filter(near)).cloned().collect();
        let (may, kind, blocked) = self.rules.judge(&text, &around, kind);
        let (y, m, d) = today.date();
        let mark = kind.filter(|_| may != May::Keep);
        let fact = Fact { subject, mark, day: format!("{y:04}-{m:02}-{d:02}"), text };
        match (may, kind) {
            (May::Never, _) if blocked => Verdict::No("Não guardei: tem uma palavra que você bloqueou na memória.".into()),
            (May::Never, kind) => {
                let kind = kind.map_or("isso", |k| KINDS[k].1);
                Verdict::No(format!("Não guardei: {kind} está como \"nunca\" nas configurações da memória."))
            }
            (May::Ask, _) => Verdict::Ask(fact),
            _ => Verdict::Keep(fact),
        }
    }

    /// `old`: what it corrects, as the model read it.
    pub fn keep(&mut self, fact: Fact, old: &str) -> Result<String, String> {
        let old = plain(old);
        let old = self.facts.iter().position(|f| !old.is_empty() && plain(&f.text) == old);
        let mut subjects = vec![fact.subject];
        subjects.extend(old.map(|i| self.facts[i].subject).filter(|s| *s != fact.subject));
        let (text, before) = (fact.text.clone(), old.map(|i| self.facts[i].clone()));
        self.change(&subjects, |facts| {
            old.map(|i| facts.remove(i));
            facts.push(fact);
        })?;
        self.last = Some((text.clone(), before, Instant::now()));
        Ok(format!("{}: \"{text}\".", if old.is_some() { "Corrigi na memória" } else { "Guardei" }))
    }

    /// Whether "esquece isso" is about something that was just kept.
    pub fn has_last(&self) -> bool {
        let recent = self.last.as_ref().filter(|l| l.2.elapsed() < RECENT);
        recent.is_some_and(|l| self.facts.iter().any(|f| f.text == l.0))
    }

    pub fn len(&self) -> usize {
        self.facts.len()
    }

    pub fn find(&self, said: &str) -> Which {
        let plain = plain(said);
        if ["last", "isso", "esse", "essa", "ultimo", "ultima"].contains(&plain.as_str()) {
            let last = self.last.as_ref().filter(|_| self.has_last());
            return last.and_then(|l| self.facts.iter().position(|f| f.text == l.0)).map_or(Which::None, Which::One);
        }
        if ["all", "tudo", "todos", "todas"].contains(&plain.as_str()) {
            return if self.facts.is_empty() { Which::None } else { Which::All };
        }
        if let Some(i) = self.facts.iter().position(|f| self::plain(&f.text) == plain) {
            return Which::One(i);
        }
        let found = self.scores(said);
        let best = found.first().map_or(0, |f| f.0);
        let found: Vec<usize> = found.into_iter().take_while(|f| f.0 == best).map(|f| f.1).collect();
        match found[..] {
            [] => Which::None,
            [one] => Which::One(one),
            _ => Which::Some(found),
        }
    }

    pub fn some(&self, which: &[usize]) -> String {
        which.iter().take(5).map(|i| format!("\"{}\"", self.facts[*i].text)).collect::<Vec<_>>().join("; ") + "."
    }

    /// What was forgotten is said, for it to be possible to ask for it again. `undo`: what it corrected is valid again.
    pub fn forget(&mut self, i: usize, undo: bool) -> Result<String, String> {
        let gone = self.facts[i].clone();
        let old = self.last.as_ref().filter(|l| undo && l.0 == gone.text).and_then(|l| l.1.clone());
        let mut subjects = vec![gone.subject];
        subjects.extend(old.as_ref().map(|o| o.subject).filter(|s| *s != gone.subject));
        self.change(&subjects, |facts| {
            facts.remove(i);
            facts.extend(old.clone());
        })?;
        let again = old.map(|o| format!(" Voltou a valer: \"{}\".", o.text)).unwrap_or_default();
        Ok(format!("{FORGOT} \"{}\".{again}", gone.text))
    }

    pub fn clear(&mut self) -> Result<(), String> {
        // not even to undo
        self.last = None;
        self.change(&[0, 1, 2, 3, 4], Vec::clear)
    }

    /// How many words of what was said each fact has, from the most to the least.
    fn scores(&self, said: &str) -> Vec<(usize, usize)> {
        let said = words(said);
        let score = |f: &Fact| {
            let mut has = words(&f.text);
            // "o que você sabe da minha saúde?"
            has.extend(f.mark.iter().flat_map(|k| words(KINDS[*k].1)));
            said.iter().filter(|w| has.iter().any(|h| same(w, h))).count()
        };
        let mut all: Vec<(usize, usize)> =
            self.facts.iter().enumerate().map(|(i, f)| (score(f), i)).filter(|s| s.0 > 0).collect();
        // the newest first, of those that are as good
        all.sort_by_key(|(score, i)| std::cmp::Reverse((*score, *i)));
        all
    }

    /// What the model always reads: all of it while it is little, and then where to look for the rest. What is sensitive is
    /// never here. It only changes when a fact does, for the model not to read it all again.
    pub fn always(&self) -> Option<String> {
        if self.facts.is_empty() {
            return None;
        }
        let (mut out, mut left) = ("[memória]\n".to_string(), ALWAYS);
        let mut more = [0; SUBJECTS.len()];
        let mut marked = [0; KINDS.len()];
        for f in &self.facts {
            match f.mark {
                Some(kind) => marked[kind] += 1,
                None if f.text.len() <= left => {
                    left -= f.text.len();
                    out += &format!("- {}\n", f.text);
                }
                None => more[f.subject] += 1,
            }
        }
        let list = |names: Vec<&str>, n: &[usize]| {
            let some = names.iter().zip(n).filter(|(_, n)| **n > 0).map(|(name, n)| format!("{name} ({n})"));
            some.collect::<Vec<_>>().join(", ")
        };
        let more = list(SUBJECTS.iter().map(|s| s.2).collect(), &more);
        if !more.is_empty() {
            out += &format!("Há mais, que recall lê: {more}.\n");
        }
        let marked = list(KINDS.iter().map(|k| k.1).collect(), &marked);
        if !marked.is_empty() {
            out += &format!("Sensível, que recall lê, só se o usuário perguntar: {marked}.\n");
        }
        Some(out.trim_end().into())
    }

    /// What has to do with what was said, and is not in `always`.
    pub fn about(&self, said: &str) -> Option<String> {
        let always = self.always()?;
        let there = |f: &Fact| always.contains(&format!("- {}", f.text));
        let (mut out, mut left) = (Vec::new(), ABOUT);
        for (_, i) in self.scores(said) {
            let f = &self.facts[i];
            if !there(f) && f.text.len() <= left {
                left -= f.text.len();
                out.push(f.text.as_str());
            }
        }
        (!out.is_empty()).then(|| format!("memória: {}", out.join("; ")))
    }

    /// For the model to answer with.
    pub fn recall(&self, about: &str) -> String {
        let said = plain(about);
        let is = |s: &(&str, &str, &str)| [plain(s.0), plain(s.1), plain(s.2)].contains(&said);
        let kind = |k: &(&str, &str)| plain(k.1) == said || k.0 == said;
        let found: Vec<usize> = if let Some(s) = SUBJECTS.iter().position(is) {
            (0..self.facts.len()).filter(|i| self.facts[*i].subject == s).collect()
        } else if let Some(k) = KINDS.iter().position(kind) {
            (0..self.facts.len()).filter(|i| self.facts[*i].mark == Some(k)).collect()
        } else {
            self.scores(about).into_iter().map(|s| s.1).collect()
        };
        let mut left = RECALLED;
        let some = found.iter().map(|i| self.facts[*i].text.as_str()).take_while(|t| {
            left = left.saturating_sub(t.len());
            left > 0
        });
        let some: Vec<&str> = some.collect();
        if some.is_empty() { "Não há nada sobre isso na memória.".into() } else { some.join("; ") + "." }
    }

    /// "O que você sabe sobre mim?"
    pub fn say(&self) -> String {
        const MOST: usize = 6;
        let (marked, open): (Vec<&Fact>, Vec<&Fact>) = self.facts.iter().partition(|f| f.mark.is_some());
        if self.facts.is_empty() {
            return "Ainda não guardei nada sobre você. Para eu guardar, diga \"lembra que\" e o que é.".into();
        }
        let mut out = Vec::new();
        if !open.is_empty() {
            let last: Vec<String> = open.iter().rev().take(MOST).map(|f| format!("\"{}\"", f.text)).collect();
            out.push(format!("Você me contou: {}.", last.join("; ")));
        }
        if open.len() > MOST {
            out.push(format!("E mais {}: pergunte por um assunto.", open.len() - MOST));
        }
        match marked.len() {
            0 => {}
            1 => out.push("Há também 1 coisa sensível, que só digo se você perguntar por ela.".into()),
            n => out.push(format!("Há também {n} coisas sensíveis, que só digo se você perguntar por elas.")),
        }
        out.join(" ")
    }
}

/// In one line, and with nothing that the file would read as something else.
fn tidy(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ").replace(['"', '[', ']'], "");
    let text = text.trim_start_matches(['-', ' ']).trim_end_matches(['.', ',', ';', ':', '!', ' ']);
    capital(&text.chars().take(LONGEST).collect::<String>())
}

/// Those that say what a text is about.
fn words(text: &str) -> Vec<String> {
    // an hour has to do with too much: "me lembra às oito" is not about the medicine of eight in the evening
    const SMALL: [&str; 70] = [
        "horas", "hora", "manha", "tarde", "noite", "meia", "meio", "dia", "que", "qual", "quais", "quem", "como", "quando",
        "onde", "quanto", "para", "pra", "pro", "por", "com", "sem", "uma", "uns", "umas", "meu", "minha", "meus", "minhas",
        "seu", "sua", "dele", "dela", "este", "esta", "esse", "essa", "isso", "isto", "aquele", "aquela", "voce", "luna",
        "nao", "sim", "mais", "muito", "ele", "ela", "eles", "elas", "sao", "foi", "ser", "tem", "tenho", "estou", "esta",
        "sabe", "lembra", "guarda", "sobre", "nome", "chama", "gosto", "coisa", "hoje", "agora", "dos", "das",
    ];
    let plain = plain(text);
    plain.split(' ').filter(|w| w.len() >= 3 && !SMALL.contains(w) && number(w).is_none()).map(String::from).collect()
}

/// "trabalho" and "trabalha".
fn same(a: &str, b: &str) -> bool {
    let n = a.len().min(b.len());
    let number = |w: &str| w.bytes().any(|b| b.is_ascii_digit());
    a == b || !number(a) && !number(b) && n >= 5 && a[..n.max(6) - 1] == b[..n.max(6) - 1] && a.len().abs_diff(b.len()) <= 3
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn rules(changes: Value) -> Rules {
        Rules::read(changes.as_object().unwrap())
    }

    fn day() -> Day {
        Day::new(2026, 12, 26).unwrap()
    }

    fn with(facts: &[(&str, &str, &str)]) -> Memory {
        let mut m = Memory::open(None, rules(json!({})));
        for (text, subject, kind) in facts {
            let Verdict::Keep(f) = m.judge(text, subject, kind, &[], day()) else { panic!("{text}") };
            m.keep(f, "").unwrap();
        }
        m
    }

    fn some() -> Memory {
        with(&[
            ("Minha irmã se chama Clara Inventada.", "people", ""),
            ("eu trabalho no Mercado Rio Claro", "user", ""),
            ("Gosto de café sem açúcar", "tastes", ""),
            ("Tenho alergia a amendoim", "user", "health"),
            ("Meu gato se chama Bolota", "people", ""),
        ])
    }

    #[test]
    fn what_is_never_kept() {
        let m = Memory::open(None, rules(json!({"memory-blocked": "projeto Vento|girafa"})));
        let around = |t: &str| vec![t.to_string()];
        for (text, kind, around) in [
            ("Minha senha é girassol", "", vec![]),
            ("O PIN do celular é 4 3 2 1", "", vec![]),
            ("O código do portão é 4321", "", vec![]),
            ("Girassol", "password", vec![]),
            // the model took out what it is
            ("Girassol azul", "", around("Lembra que a minha senha é girassol azul.")),
            ("Meu CPF começa com 529", "", vec![]),
            ("4321", "", around("Lembra que a minha senha é 4 3 2 1.")),
            // numbers that obey their sum, of nobody
            ("529.982.247-25", "", vec![]),
            ("O número é 52998224725", "", vec![]),
            ("4111 1111 1111 1111", "", vec![]),
            ("Minha chave pix é banana", "", vec![]),
            ("O projeto vento atrasou", "", vec![]),
            ("Gosto de girafa", "", vec![]),
        ] {
            let verdict = m.judge(text, "user", kind, &around, day());
            assert!(matches!(verdict, Verdict::No(_)), "{text}: {verdict:?}");
        }
        // what was said before about something else does not count
        let before = ["Lembra que eu gosto de café.", "Minha senha é girassol."].map(String::from);
        assert!(matches!(m.judge("Gosto de café", "tastes", "", &before, day()), Verdict::Keep(_)));
    }

    #[test]
    fn what_the_settings_say() {
        let judge = |changes: Value, text: &str, kind: &str| match Memory::open(None, rules(changes)).judge(
            text,
            "user",
            kind,
            &[],
            day(),
        ) {
            Verdict::Keep(f) => {
                if f.mark.is_some() {
                    "mark"
                } else {
                    "keep"
                }
            }
            Verdict::Ask(_) => "ask",
            Verdict::No(_) => "no",
        };
        for (text, kind) in [
            ("Tenho alergia a amendoim", ""),
            ("Não posso comer amendoim", "health"),
            ("Meu salário caiu", ""),
            ("Moro na Rua das Pedras Inventadas", ""),
            ("Meu número é (11) 91234-5678", ""),
            ("Minha vizinha está triste", "others"),
        ] {
            assert_eq!(judge(json!({}), text, kind), "mark", "{text}");
        }
        for text in [
            "Gosto de samba",
            "Trabalho das 9 às 18",
            "Meu projeto tem 1500 peças",
            "Nasci em 25/12/1990",
            "A identidade visual do projeto é azul",
            "Uso o programa Rgb",
        ] {
            assert_eq!(judge(json!({}), text, "none"), "keep", "{text}");
        }
        let all = |choice: &str| Value::Object(KINDS.iter().map(|k| (format!("memory-{}", k.0), choice.into())).collect());
        for (choice, then) in [("never", "no"), ("ask", "ask"), ("mark", "mark"), ("keep", "keep"), ("x", "no")] {
            for (kind, _) in KINDS {
                assert_eq!(judge(all(choice), "Algo", kind), then, "{kind} {choice}");
            }
        }
        // of two kinds, the most careful
        assert_eq!(judge(json!({"memory-password": "keep"}), "Minha senha é o meu CPF", ""), "no");
        assert_eq!(judge(json!({"memory-password": "keep"}), "Minha senha é girassol", ""), "keep");
    }

    #[test]
    fn what_a_model_may_change() {
        let m = some();
        for (subject, kind, right) in [
            ("tastes", "none", (2, None)),
            ("user", "tastes", (2, None)),
            ("none", "none", (0, None)),
            ("money", "money", (0, Some(4))),
            ("people", ANOTHER, (1, Some(6))),
        ] {
            let Verdict::Keep(f) = m.judge("Algo novo", subject, kind, &[], day()) else { panic!() };
            assert_eq!((f.subject, f.mark), right, "{subject} {kind}");
        }
    }

    #[test]
    fn they_outlive_a_restart() {
        let folder = std::env::temp_dir().join(format!("luna_memory_{}", std::process::id()));
        let open = || Memory::open(Some(folder.clone()), rules(json!({})));
        let mut m = open();
        assert!(m.len() == 0 && m.always().is_none() && !folder.exists());
        for f in &some().facts {
            m.keep(f.clone(), "").unwrap();
        }
        let mut again = open();
        let sorted = |m: &Memory| {
            let mut all: Vec<String> = m.facts.iter().map(|f| format!("{} {}", f.subject, f.line())).collect();
            all.sort();
            all
        };
        assert_eq!(sorted(&again), sorted(&m));
        let file = folder.join("voce.txt");
        let text = std::fs::read_to_string(&file).unwrap();
        assert_eq!(text, "- 2026-12-26 Eu trabalho no Mercado Rio Claro\r\n- 2026-12-26 [saúde] Tenho alergia a amendoim\r\n");
        // lines of the user, in the notepad
        std::fs::write(&file, format!("\u{feff}{text}\r\nToco violão\r\n- [x] Moro longe\n")).unwrap();
        again = open();
        let own: Vec<&str> = again.facts.iter().filter(|f| f.day.is_empty()).map(|f| f.text.as_str()).collect();
        assert_eq!(own, ["Toco violão", "Moro longe"]);
        // in another encoding it is kept apart
        std::fs::write(folder.join("gostos.txt"), b"- caf\xe9").unwrap();
        again = open();
        assert!(folder.join("gostos.txt.broken").is_file() && again.facts.iter().all(|f| f.subject != 2));
        again.clear().unwrap();
        assert!(!file.exists() && open().len() == 0);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn correcting_and_forgetting() {
        let mut m = some();
        let Verdict::Keep(f) = m.judge("Trabalho na Padaria Lagoa", "user", "", &[], day()) else { panic!() };
        assert_eq!(
            m.keep(f, "eu trabalho no mercado Rio Claro.").unwrap(),
            "Corrigi na memória: \"Trabalho na Padaria Lagoa\"."
        );
        assert!(m.len() == 5 && m.has_last());
        assert!(matches!(m.judge("trabalho na padaria lagoa!", "user", "", &[], day()), Verdict::No(_)));
        assert_eq!(m.find("isso"), Which::One(4));
        assert_eq!(
            m.forget(4, true).unwrap(),
            "Esqueci: \"Trabalho na Padaria Lagoa\". Voltou a valer: \"Eu trabalho no Mercado Rio Claro\"."
        );
        assert!(!m.has_last() && m.find("isso") == Which::None);
        assert_eq!(m.find("o nome da minha irmã"), Which::One(0));
        assert_eq!(m.find("alergia"), Which::One(2));
        assert_eq!(m.find("trabalho"), Which::One(4));
        assert_eq!(m.forget(1, false).unwrap(), "Esqueci: \"Gosto de café sem açúcar\".");
        assert_eq!([m.find("foguete"), m.find("tudo")], [Which::None, Which::All]);
        let m = with(&[("Meu carro é azul", "user", ""), ("O carro da Lia é verde", "people", "")]);
        assert_eq!(m.find("o carro"), Which::Some(vec![1, 0]));
    }

    #[test]
    fn what_the_model_reads() {
        let m = some();
        let always = m.always().unwrap();
        assert!(always.starts_with("[memória]\n- Minha irmã se chama Clara Inventada\n") && !always.contains("amendoim"));
        assert!(always.ends_with("só se o usuário perguntar: saúde (1)."));
        // it comes by itself only when it is about that
        assert_eq!(m.about("Posso comer amendoim?").as_deref(), Some("memória: Tenho alergia a amendoim"));
        let m = with(&[("Tomo remédio para pressão às oito da noite", "user", "health")]);
        assert_eq!([m.about("Me lembra às oito."), m.about("São oito horas em Brasília.")], [None, None]);
        assert!(m.about("Que remédio eu tomo?").is_some());
        let m = some();
        assert_eq!([m.about("Como se chama a minha irmã?"), m.about("Que horas são?")], [None, None]);
        assert_eq!(m.recall("saúde"), "Tenho alergia a amendoim.");
        assert_eq!(m.recall("pessoas"), "Minha irmã se chama Clara Inventada; Meu gato se chama Bolota.");
        assert_eq!(m.recall("foguete"), "Não há nada sobre isso na memória.");
        assert!(m.say().contains("Bolota") && !m.say().contains("amendoim") && m.say().contains("1 coisa sensível"));

        // when there is a lot, all of it stays within reach, and what is always read does not grow
        let many: Vec<String> = (0..300).map(|i| format!("O objeto{i} fica na gaveta de número {i}")).collect();
        let many: Vec<(&str, &str, &str)> = many.iter().map(|t| (t.as_str(), "routine", "")).collect();
        let m = with(&many);
        let always = m.always().unwrap();
        assert!(always.len() < ALWAYS + 400 && always.contains("rotina (2"), "{}", always.len());
        assert!(m.about("Onde fica o objeto250?").unwrap().starts_with("memória: O objeto250 "));
        assert!(m.about("Onde fica a gaveta?").unwrap().len() <= ABOUT + 100);
        assert!(m.recall("rotina").len() <= RECALLED + 200);
    }
}
