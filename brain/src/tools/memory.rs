//! What Luna does with what she was told to remember, which is in luna_common::memory: what enters, what leaves and what the
//! model reads. `Luna` changes the same files, and the rules, while this is open.

use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

pub use luna_common::memory::{Fact, KINDS, Rules, SUBJECTS};
use luna_common::memory::{May, Seen, Store, digits, seen, tidy};
use luna_common::{note, process, settings};
use regex::Regex;
use serde_json::Map;

use crate::llm::Call;

use super::day::{Day, MONTHS};
use crate::shortcut::{number, plain};

/// Letters of what is always told to the model: some 450 tokens, of the thousand that nothing else uses.
const ALWAYS: usize = 1500;
/// And of what a question brings with it.
const ABOUT: usize = 600;
const RECALLED: usize = 1500;
/// "Esquece isso" is about the last one for this long.
const RECENT: Duration = Duration::from_secs(10 * 60);

/// How it says that it forgot something.
pub const FORGOT: &str = "Esqueci:";

/// Facts of each time that it looks for them alone.
const MOST_ALONE: usize = 3;

/// What the model is told that the kind of "others" is: with that name, it was used for all that is none of the others.
pub const ANOTHER: &str = "another_person";

/// What to do with a fact that somebody asked to keep.
#[derive(Debug, PartialEq)]
pub enum Verdict {
    Keep(Fact),
    Ask(Fact),
    /// What to say.
    No(String),
}

/// A fact, and what it corrects.
pub type Found = (Fact, String);

#[derive(Debug, PartialEq)]
pub enum Which {
    None,
    One(usize),
    Some(Vec<usize>),
    All,
}

pub struct Memory {
    store: Store,
    rules: Rules,
    /// Where the rules are, and how it was when they were read. None: they do not change.
    settings: Option<(PathBuf, Seen)>,
    /// The text of the last one that was kept, and when.
    last: Option<(String, Instant)>,
    /// The day in which what was over left.
    day: Option<Day>,
}

impl Memory {
    /// `folder`: None is only here.
    pub fn open(folder: Option<PathBuf>, rules: Rules) -> Memory {
        Memory { store: Store::open(folder), rules, settings: None, last: None, day: None }
    }

    /// The rules are read again when this file changes.
    pub fn watching(self, settings: PathBuf) -> Memory {
        Memory { settings: Some((settings, None)), ..self }
    }

    /// What another program changed, and whether that was in the facts.
    pub fn refresh(&mut self) -> bool {
        if let Some((file, before)) = &mut self.settings {
            let now = seen(file);
            if now != *before {
                *before = now;
                // with something wrong in it, what was valid goes on
                match settings::read(file) {
                    Ok(saved) => self.rules = Rules::read(&saved.unwrap_or_default()),
                    Err(e) => note!("{} {e}", process::now()),
                }
            }
        }
        let changed = self.store.refresh().unwrap_or_else(|e| {
            note!("{} {e}", process::now());
            false
        });
        let today = Day::today();
        if self.day.replace(today) != Some(today)
            && let Err(e) = self.store.expire(&today.iso())
        {
            note!("{} {e}", process::now());
        }
        changed
    }

    pub fn on(&self) -> bool {
        self.rules.on
    }

    fn facts(&self) -> &[Fact] {
        self.store.facts()
    }

    /// For the cases of `brain_bench/`: the subject, the kind and the fact in each line, and nothing on the disk.
    pub fn invented(lines: &str) -> Memory {
        let mut memory = Memory::open(None, Rules::read(&Map::new()));
        for line in lines.lines() {
            let mut parts = line.splitn(3, '\t');
            let mut part = || parts.next().unwrap_or_default();
            let (subject, kind, text) = (part(), part(), part());
            if let Verdict::Keep(fact) = memory.judge(text, subject, kind, &[], Day(0)) {
                memory.store.change(|facts| facts.push(fact)).unwrap();
            }
        }
        memory
    }

    /// Whether it looks for what to keep in what was said, with "ei luna" or not.
    pub fn alone(&self, called: bool) -> bool {
        self.rules.alone && (called || self.rules.follow_up)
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
        if self.facts().iter().any(|f| plain(&f.text) == plain(&text)) {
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
        let mark = kind.filter(|_| may != May::Keep);
        let fact = Fact { subject, mark, day: today.iso(), text, until: String::new(), before: None };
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

    /// What to keep, and what to ask about, of what the model asked for with nobody asking it to. It is not trusted: what the
    /// user did not say does not enter, nor what would be wrong tomorrow. `new`: what was said since the last time, and `told`
    /// all that the user told in this conversation.
    pub fn learn(&self, calls: &[Call], new: &[String], told: &[String], today: Day) -> (Vec<Found>, Vec<Found>) {
        let (mut keep, mut ask): (Vec<Found>, _) = (Vec::new(), Vec::new());
        for (_, args) in calls.iter().filter(|c| c.0 == "remember").take(MOST_ALONE) {
            let arg = |key: &str| args[key].as_str().unwrap_or_default().trim();
            let (old, (fact, until)) = (arg("replaces"), ending(arg("fact"), today));
            // it is already over, or nobody knows when it will be
            let Ok(day) = until else { continue };
            let fact = as_said(&fact, &new.join(" "));
            if !comes_from(&fact, old, new, told, day.is_some(), today) {
                continue;
            }
            // what somebody prefers to be called is not a new name
            let old = if plain(old).starts_with("me chamo ") && !plain(&fact).contains("me chamo ") && CALLED.is_match(&fact) {
                ""
            } else {
                old
            };
            if old.is_empty() && self.facts().iter().any(|f| says_the_same(&f.text, &fact)) {
                continue;
            }
            // twice in the same answer, and only one of them may say what it corrects
            if let Some(k) = keep.iter_mut().chain(&mut ask).find(|k| says_the_same(&k.0.text, &fact)) {
                if k.1.is_empty() {
                    k.1 = old.to_string();
                }
                continue;
            }
            // what it was taken from tells what it is
            let mut around = told.to_vec();
            around.sort_by_key(|t| std::cmp::Reverse(shared(&fact, t)));
            let with_end = |f: Fact| (Fact { until: day.map(Day::iso).unwrap_or_default(), ..f }, old.to_string());
            match self.judge(&fact, arg("subject"), arg("kind"), &around, today) {
                Verdict::Keep(fact) => keep.push(with_end(fact)),
                Verdict::Ask(fact) => ask.push(with_end(fact)),
                Verdict::No(_) => {}
            }
        }
        (keep, ask)
    }

    /// `old`: what it corrects, as the model read it.
    pub fn keep(&mut self, fact: Fact, old: &str) -> Result<String, String> {
        let text = fact.text.clone();
        Ok(match self.put(fact, old)? {
            None => "Não guardei: as configurações da memória não deixam mais.".into(),
            Some(true) => format!("Corrigi na memória: \"{text}\"."),
            Some(false) => format!("Guardei: \"{text}\"."),
        })
    }

    /// Whether it corrected another one, or None if it may not be there.
    pub fn put(&mut self, fact: Fact, old: &str) -> Result<Option<bool>, String> {
        // the rules may have changed since it was asked
        if !self.rules.allows(&fact) {
            return Ok(None);
        }
        let (old, text) = (plain(old), fact.text.clone());
        let rules = &self.rules;
        let corrected = self.store.change(|facts| {
            let old = facts.iter().position(|f| !old.is_empty() && plain(&f.text) == old).map(|i| facts.remove(i));
            facts.push(match &old {
                Some(old) => fact.correcting(old, rules),
                None => fact,
            });
            old.is_some()
        })?;
        self.last = Some((text, Instant::now()));
        Ok(Some(corrected))
    }

    /// Whether "esquece isso" is about something that was just kept.
    pub fn has_last(&self) -> bool {
        let recent = self.last.as_ref().filter(|l| l.1.elapsed() < RECENT);
        recent.is_some_and(|l| self.facts().iter().any(|f| f.text == l.0))
    }

    pub fn len(&self) -> usize {
        self.facts().len()
    }

    pub fn find(&self, said: &str) -> Which {
        let plain = plain(said);
        if ["last", "isso", "esse", "essa", "ultimo", "ultima"].contains(&plain.as_str()) {
            let last = self.last.as_ref().filter(|_| self.has_last());
            return last.and_then(|l| self.facts().iter().position(|f| f.text == l.0)).map_or(Which::None, Which::One);
        }
        if ["all", "tudo", "todos", "todas"].contains(&plain.as_str()) {
            return if self.facts().is_empty() { Which::None } else { Which::All };
        }
        if let Some(i) = self.facts().iter().position(|f| self::plain(&f.text) == plain) {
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
        which.iter().take(5).map(|i| format!("\"{}\"", self.facts()[*i].text)).collect::<Vec<_>>().join("; ") + "."
    }

    /// What was forgotten is said, for it to be possible to ask for it again. `undo`: what it corrected is valid again.
    pub fn forget(&mut self, i: usize, undo: bool) -> Result<String, String> {
        let gone = self.facts()[i].clone();
        let recent = undo && self.last.as_ref().is_some_and(|l| l.0 == gone.text);
        let old = gone.undone(&self.rules).filter(|_| recent).map(|old| Fact { before: None, ..old });
        let again = old.as_ref().map(|o| format!(" Voltou a valer: \"{}\".", o.text)).unwrap_or_default();
        if !self.store.replace(&gone, old)? {
            return Err("it was changed by another program".into());
        }
        Ok(format!("{FORGOT} \"{}\".{again}", gone.text))
    }

    pub fn clear(&mut self) -> Result<(), String> {
        self.last = None;
        self.store.change(Vec::clear)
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
            self.facts().iter().enumerate().map(|(i, f)| (score(f), i)).filter(|s| s.0 > 0).collect();
        // the newest first, of those that are as good
        all.sort_by_key(|(score, i)| std::cmp::Reverse((*score, *i)));
        all
    }

    /// What the model always reads: all of it while it is little, and then where to look for the rest. What is sensitive is
    /// never here. It only changes when a fact does, for the model not to read it all again.
    pub fn always(&self) -> Option<String> {
        if self.facts().is_empty() {
            return None;
        }
        let (mut out, mut left) = ("[memória]\n".to_string(), ALWAYS);
        let mut more = [0; SUBJECTS.len()];
        let mut marked = [0; KINDS.len()];
        for f in self.facts() {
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
            let f = &self.facts()[i];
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
            (0..self.facts().len()).filter(|i| self.facts()[*i].subject == s).collect()
        } else if let Some(k) = KINDS.iter().position(kind) {
            (0..self.facts().len()).filter(|i| self.facts()[*i].mark == Some(k)).collect()
        } else {
            self.scores(about).into_iter().map(|s| s.1).collect()
        };
        let mut left = RECALLED;
        let some = found.iter().map(|i| self.facts()[*i].text.as_str()).take_while(|t| {
            left = left.saturating_sub(t.len());
            left > 0
        });
        let some: Vec<&str> = some.collect();
        if some.is_empty() { "Não há nada sobre isso na memória.".into() } else { some.join("; ") + "." }
    }

    /// "O que você sabe sobre mim?"
    pub fn say(&self) -> String {
        const MOST: usize = 6;
        let (marked, open): (Vec<&Fact>, Vec<&Fact>) = self.facts().iter().partition(|f| f.mark.is_some());
        if self.facts().is_empty() {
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

/// "Prefiro que me chamem de Bê", "Pode me chamar de Bê".
static CALLED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\b(me cham(em|e|ar|am)|cham(em|e)-me)\b").unwrap());

/// "Tenho prova (até 2026-09-20)", or with no parentheses if it is in digits: the fact, and its last day. The error is a day that is over or does not exist. It is not
/// an argument of the tool: with one more, the smaller model got worse at what has nothing to do with it.
pub fn ending(fact: &str, today: Day) -> (String, Result<Option<Day>, ()>) {
    static END: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\s*(?:\(at[eé] (?:o )?([^)]+)\)|,? at[eé] (\d{4}-\d\d-\d\d))[.\s]*$").unwrap());
    let Some(c) = END.captures(fact) else { return (fact.into(), Ok(None)) };
    let day = Day::read(c.get(1).or(c.get(2)).unwrap().as_str(), today).filter(|d| *d >= today);
    (fact[..c.get(0).unwrap().start()].into(), day.map(Some).ok_or(()))
}

/// "Trabalha com pão", of who said "eu trabalho com pão": as the user would say it, for it to be found and corrected later. The
/// words are always the ones that the user said.
pub fn as_said(fact: &str, said: &str) -> String {
    const ODD: [(&str, &str); 14] = [
        ("e", "sou"),
        ("tem", "tenho"),
        ("vai", "vou"),
        ("esta", "estou"),
        ("foi", "fui"),
        ("faz", "faço"),
        ("fez", "fiz"),
        ("quer", "quero"),
        ("veio", "vim"),
        ("sabe", "sei"),
        ("pode", "posso"),
        ("teve", "tive"),
        ("se", "me"),
        ("ve", "vejo"),
    ];
    const ENDS: [(&str, &str); 7] =
        [("cou", "quei"), ("gou", "guei"), ("ou", "ei"), ("eu", "i"), ("iu", "i"), ("a", "o"), ("e", "o")];
    let said: Vec<&str> = said.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric())).collect();
    if !said.iter().any(|w| ["eu", "me"].contains(&plain(w).as_str())) {
        return fact.into();
    }
    let mine = |word: &str| {
        let word = plain(word);
        let odd = ODD.iter().filter(|o| o.0 == word).map(|o| plain(o.1));
        let end = |(his, mine): &(&str, &str)| word.strip_suffix(his).filter(|s| s.len() > 1).map(|s| format!("{s}{mine}"));
        let forms: Vec<String> = odd.chain(ENDS.iter().filter_map(end)).collect();
        // what the user said of somebody else stays as it is
        let his = said.iter().any(|w| plain(w) == word);
        said.iter().find(|w| !his && forms.contains(&plain(w))).copied()
    };
    // where a verb may be: at the start, and after these
    let (mut out, mut verb) = (Vec::new(), true);
    for (i, word) in fact.split_whitespace().enumerate() {
        let bare = word.trim_end_matches([',', '.', ';']);
        let new = mine(bare).filter(|_| verb).map(str::to_lowercase);
        verb = new.as_deref() == Some("me") || ["nao", "e", "mas", "so", "tambem", "ja"].contains(&plain(bare).as_str());
        let new = new.unwrap_or_else(|| bare.into());
        let mut letters = new.chars();
        let new = match letters.next() {
            Some(first) if i == 0 => first.to_uppercase().chain(letters).collect(),
            _ => new,
        };
        out.push(new + &word[bare.len()..]);
    }
    out.join(" ")
}

/// How many words of the fact are in what was said, in any form: "viajo" and "viajar".
fn shared(fact: &str, said: &str) -> usize {
    let said = words(said);
    let near = |a: &str, b: &str| same(a, b) || a.len().min(b.len()) >= 5 && a[..4] == b[..4];
    words(fact).iter().filter(|w| said.iter().any(|s| near(w, s))).count()
}

/// Whether the user said it, and part of it now. What it corrects was said before, and the model may count when it was.
/// And it has to be as true in a month: "amanhã" is not.
fn comes_from(fact: &str, old: &str, new: &[String], told: &[String], ends: bool, today: Day) -> bool {
    let near = format!(" {} ", plain(fact));
    let moves = ["hoje", "amanha", "ontem", "anteontem", "que vem", "essa semana", "esta semana", "esse mes", "este mes"];
    if moves.iter().any(|m| near.contains(&format!(" {m} "))) {
        return false;
    }
    let all = told.join(" ");
    // a number may be said in many ways, but not out of nothing
    let numbers = plain(&all).split(' ').any(|w| number(w).is_some());
    let made_up = !ends && !numbers && !digits(&fact.replace(&today.date().0.to_string(), "")).is_empty();
    let when = |w: &&String| ["desde", "ano", "anos", "mes"].contains(&w.as_str()) || MONTHS.iter().any(|m| plain(m) == **w);
    let n = words(fact).iter().filter(|w| !when(w)).count();
    !made_up && n > 0 && shared(fact, &new.join(" ")) > 0 && shared(fact, &format!("{all} {old}")) * 5 >= n * 3
}

/// "Gosto de café" is in "Gosto de café sem açúcar", and not in "Não gosto de café".
fn says_the_same(there: &str, fact: &str) -> bool {
    let no = |t: &str| plain(t).split(' ').any(|w| ["nao", "nunca", "odeio", "detesto", "parei"].contains(&w));
    let (fact, there, equal) = (words(fact), words(there), no(there) == no(fact));
    equal && !fact.is_empty() && fact.iter().all(|w| there.iter().any(|t| same(w, t)))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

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
    fn as_the_user_would_say_it() {
        for (said, fact, right) in [
            ("Eu trabalho com pão.", "Trabalha com pão", "Trabalho com pão"),
            ("Eu nasci em três de abril.", "Nasceu em 3 de abril", "Nasci em 3 de abril"),
            ("Eu troquei de carro e tenho um fusca.", "Trocou de carro e tem um fusca", "Troquei de carro e tenho um fusca"),
            ("Eu não como jiló.", "Não come jiló", "Não como jiló"),
            ("Eu me chamo Beto Inventado.", "Se chama Beto Inventado", "Me chamo Beto Inventado"),
            ("Eu sou canhoto.", "É canhoto", "Sou canhoto"),
            // of somebody else, already right, and with other words
            ("Eu moro com a Clara, que trabalha na padaria.", "Clara trabalha na padaria", "Clara trabalha na padaria"),
            ("A minha irmã mora em Rio Claro.", "Mora em Rio Claro", "Mora em Rio Claro"),
            ("Eu moro em Rio Claro.", "Moro em Rio Claro", "Moro em Rio Claro"),
            ("Eu adoro chá.", "Gosta de chá", "Gosta de chá"),
        ] {
            assert_eq!(as_said(fact, said), right, "{said}");
        }
    }

    #[test]
    fn what_it_finds_alone() {
        let today = Day::new(2026, 9, 2).unwrap();
        let m = Memory::invented("tastes\tnone\tGosto de café sem açúcar\nuser\tnone\tTrabalho no Mercado Rio Claro");
        let find = |said: &str, fact: &str, old: &str, until: &str| {
            let call = (
                "remember".to_string(),
                json!({"fact": format!("{fact}{until}"), "subject": "user", "kind": "none", "replaces": old}),
            );
            let said = [said.to_string()];
            m.learn(&[call], &said, &said, today).0.pop().map(|(f, old)| (f.text, f.until, old))
        };
        let kept = |text: &str, until: &str, old: &str| Some((text.to_string(), until.to_string(), old.to_string()));
        let said = "Agora eu trabalho na Padaria Lagoa.";
        let old = "Trabalho no Mercado Rio Claro";
        assert_eq!(find(said, "Trabalho na Padaria Lagoa", old, ""), kept("Trabalho na Padaria Lagoa", "", old));
        let said = "Sexta eu viajo para a Serra do Papel e volto no dia dez.";
        assert_eq!(
            find(said, "Vou viajar para a Serra do Papel", "", " (até 2026-09-10)"),
            kept("Vou viajar para a Serra do Papel", "2026-09-10", "")
        );
        assert_eq!(
            find(said, "Vou viajar para a Serra do Papel", "", " até 2026-09-10"),
            kept("Vou viajar para a Serra do Papel", "2026-09-10", "")
        );
        // a nickname does not take the name away, and a new name does
        let name = "Me chamo Beto Inventado";
        let nick = "Prefiro que me chamem de Bê";
        assert_eq!(find("Eu prefiro que me chamem de Bê.", nick, name, ""), kept(nick, "", ""));
        let new = "Me chamo Beto Imaginário";
        assert_eq!(find("Na verdade eu me chamo Beto Imaginário.", new, name, ""), kept(new, "", name));
        // twice, and only the second time with what it corrects
        let said = ["Agora eu trabalho na Padaria Lagoa.".to_string()];
        let twice = ["", old].map(|old| {
            let args = json!({"fact": "Trabalho na Padaria Lagoa", "subject": "user", "kind": "none", "replaces": old});
            ("remember".to_string(), args)
        });
        let found = m.learn(&twice, &said, &said, today).0;
        assert_eq!(found.iter().map(|f| f.1.as_str()).collect::<Vec<_>>(), [old]);
        for (said, fact, until) in [
            // not said, wrong tomorrow, already over, already there, and a number from nowhere
            ("Me conta uma piada.", "Gosto de piadas de português", ""),
            ("Amanhã eu viajo para a Serra.", "Viajo amanhã para a Serra", ""),
            ("Viajei para a Serra.", "Vou viajar para a Serra", " (até 2026-08-01)"),
            ("Eu gosto de café.", "Gosto de café", ""),
            ("Eu tenho uns gatos.", "Tenho 3 gatos", ""),
        ] {
            assert_eq!(find(said, fact, "", until), None, "{fact}");
        }
        assert!(find("Eu não gosto mais de café.", "Não gosto de café", "", "").is_some());
        assert!(find("Eu não como carne faz três anos.", "Não como carne desde 2023", "", "").is_some());
        assert!(find("O violão quebrou mês passado.", "Meu violão quebrou em agosto de 2026", "", "").is_some());
        assert!(find("Eu parei com o café, agora só chá.", "Parei com o café, agora só tomo chá", "", "").is_some());
        assert!(find("Eu tenho três gatos.", "Tenho 3 gatos", "", "").is_some());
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
        for f in some().facts() {
            m.keep(f.clone(), "").unwrap();
        }
        let mut again = open();
        let sorted = |m: &Memory| {
            let mut all: Vec<String> = m.facts().iter().map(|f| format!("{} {}", f.subject, f.line())).collect();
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
        let own: Vec<&str> = again.facts().iter().filter(|f| f.day.is_empty()).map(|f| f.text.as_str()).collect();
        assert_eq!(own, ["Toco violão", "Moro longe"]);
        // in another encoding it is kept apart
        std::fs::write(folder.join("gostos.txt"), b"- caf\xe9").unwrap();
        again = open();
        assert!(folder.join("gostos.txt.broken").is_file() && again.facts().iter().all(|f| f.subject != 2));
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
