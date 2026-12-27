//! What cannot be undone waits for the user to say its own word: "pode desligar". A "sim" is not enough, for it may come
//! from the TV. Nothing else makes a `Yes`, and what cannot be undone cannot be called without one.

use std::time::{Duration, Instant};

use super::memory::Fact;
use crate::shortcut::plain;

/// After this long, the same words are a new request, and are asked about again.
const WAITS: Duration = Duration::from_secs(30);

/// The user said the word.
#[derive(Debug)]
pub struct Yes(());

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Power {
    Off,
    Restart,
    Sleep,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    /// The programs, by name. None: all of them.
    Close(Option<Vec<String>>),
    /// And in how many minutes.
    Power(Power, i64),
    /// All the reminders and timers.
    Forget,
    /// What the user wants to be asked about before it is kept, and what each of them corrects.
    Keep(Vec<(Fact, String)>),
    /// All of the memory.
    Erase,
}

impl Act {
    /// Its word, as it is said after "pode".
    pub fn word(&self) -> &'static str {
        match self {
            Act::Close(_) => "fechar",
            Act::Power(Power::Off, _) => "desligar",
            Act::Power(Power::Restart, _) => "reiniciar",
            Act::Power(Power::Sleep, _) => "suspender",
            Act::Forget => "apagar",
            Act::Keep(_) => "guardar",
            Act::Erase => "esquecer",
        }
    }

    /// "desligar", "desliga", "desligue".
    fn is_word(&self, said: &str) -> bool {
        let word = self.word();
        let (root, other) = match self {
            Act::Close(_) => ("fech", "feche"),
            Act::Power(Power::Off, _) => ("deslig", "desligue"),
            Act::Power(Power::Restart, _) => ("reinici", "reinicie"),
            Act::Power(Power::Sleep, _) => ("suspend", "suspenda"),
            Act::Forget => ("apag", "apague"),
            Act::Keep(_) => ("guard", "guarde"),
            // "esquece isso" is also how people give up
            Act::Erase => return said == word || said == "esqueca",
        };
        let now = if word.ends_with("er") { "e" } else { "a" };
        said == word || said == other || said.strip_prefix(root) == Some(now)
    }

    /// Words that name what was asked, and change nothing.
    fn may_say(&self, said: &str) -> bool {
        match self {
            Act::Close(None) => ["tudo", "todos", "programas"].contains(&said),
            Act::Close(Some(names)) => names.iter().any(|n| plain(n).split(' ').any(|w| w == said)),
            Act::Power(..) => ["computador", "pc", "maquina"].contains(&said),
            Act::Forget => ["tudo", "todos", "lembretes", "timers"].contains(&said),
            Act::Keep(_) => ["memoria"].contains(&said),
            Act::Erase => ["tudo", "memoria"].contains(&said),
        }
    }
}

#[derive(Debug)]
pub struct Waiting {
    pub act: Act,
    since: Instant,
}

/// What was said while something waits.
#[derive(Debug)]
pub enum Said {
    Yes(Yes),
    No,
    /// It agrees, without the word.
    Almost,
    /// It is about something else.
    Other,
}

/// What it asks ends like this.
pub fn how(act: &Act) -> String {
    format!("Para confirmar, diga \"pode {}\".", act.word())
}

pub fn is_question(text: &str) -> bool {
    text.contains("Para confirmar, diga \"pode ")
}

impl Waiting {
    pub fn new(act: Act) -> Waiting {
        Waiting { act, since: Instant::now() }
    }

    pub fn over(&self) -> bool {
        self.since.elapsed() > WAITS
    }

    pub fn hear(&self, text: &str) -> Said {
        const AGREES: [&str; 22] = [
            "sim", "isso", "claro", "ok", "ta", "bom", "certo", "confirmo", "confirma", "quero", "pode", "uhum", "aham",
            "manda", "ver", "vai", "com", "certeza", "positivo", "beleza", "e", "exato",
        ];
        const AROUND: [&str; 14] =
            ["o", "a", "os", "as", "por", "favor", "agora", "ja", "luna", "ei", "mesmo", "assim", "esse", "eu"];
        const NO: [&str; 9] = ["nao", "cancela", "cancelar", "deixa", "esquece", "espera", "para", "desisto", "melhor"];
        let said = plain(text);
        let words: Vec<&str> = said.split_whitespace().collect();
        if self.act == Act::Erase && words == ["esquece", "tudo"] {
            return Said::Almost;
        }
        // wherever it is: "pode fechar não"
        if words.contains(&"nao") || words.first().is_some_and(|w| NO.contains(w)) {
            return Said::No;
        }
        let known = |w: &&str| AGREES.contains(w) || AROUND.contains(w) || self.act.is_word(w) || self.act.may_say(w);
        // a whole sentence, or it is something else: "pode desligar a TV"
        if words.is_empty() || !words.iter().all(known) {
            return Said::Other;
        }
        if words.iter().any(|w| self.act.is_word(w)) {
            Said::Yes(Yes(()))
        } else if words.iter().any(|w| AGREES.contains(w)) {
            Said::Almost
        } else {
            Said::Other
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(act: &Act, text: &str) -> &'static str {
        match Waiting::new(act.clone()).hear(text) {
            Said::Yes(_) => "yes",
            Said::No => "no",
            Said::Almost => "almost",
            Said::Other => "other",
        }
    }

    #[test]
    fn only_the_word_of_the_action() {
        let off = Act::Power(Power::Off, 0);
        for text in [
            "Pode desligar.",
            "Desliga.",
            "Sim, desliga o computador.",
            "Pode desligar agora, por favor.",
            "Confirmo, pode desligar!",
        ] {
            assert_eq!(said(&off, text), "yes", "{text}");
        }
        for text in ["Sim.", "Pode.", "Isso.", "Claro, pode sim.", "Tá bom.", "Confirmo."] {
            assert_eq!(said(&off, text), "almost", "{text}");
        }
        for text in
            ["Não.", "Não desliga.", "Não, pode desligar não.", "Pode desligar não.", "Cancela.", "Deixa pra lá.", "Espera."]
        {
            assert_eq!(said(&off, text), "no", "{text}");
        }
        for text in [
            "",
            "Pode desligar a TV.",
            "Pode fechar.",
            "Pode reiniciar.",
            "Desliga o som.",
            "Que horas são?",
            "Ele mandou desligar o motor.",
            "Quando pode desligar?",
            "Desligar",
            "o",
        ] {
            let right = if text == "Desligar" { "yes" } else { "other" };
            assert_eq!(said(&off, text), right, "{text}");
        }
    }

    #[test]
    fn each_action_has_its_own() {
        let word = Act::Close(Some(vec!["Word".into(), "Google Chrome".into()]));
        let acts = [
            word.clone(),
            Act::Close(None),
            Act::Power(Power::Off, 5),
            Act::Power(Power::Restart, 0),
            Act::Power(Power::Sleep, 0),
            Act::Forget,
            Act::Keep(Vec::new()),
            Act::Erase,
        ];
        for act in &acts {
            assert!(is_question(&how(act)));
            for other in &acts {
                let right = if act.word() == other.word() { "yes" } else { "other" };
                assert_eq!(said(act, &format!("Pode {}.", other.word())), right, "{act:?} {other:?}");
            }
        }
        assert_eq!(
            [said(&word, "Pode fechar o Word e o Chrome."), said(&word, "Pode fechar o Excel."), said(&word, "Fecha tudo.")],
            ["yes", "other", "other"]
        );
        for (act, text) in [
            (&acts[3], "Reinicia."),
            (&acts[4], "Pode suspender."),
            (&acts[4], "Suspende."),
            (&acts[5], "Apaga tudo."),
            (&acts[1], "Feche."),
            (&acts[6], "Pode guardar isso."),
            (&acts[7], "Pode esquecer tudo."),
        ] {
            assert_eq!(said(act, text), "yes", "{text}");
        }
        for (text, right) in
            [("Esquece.", "no"), ("Esquece isso.", "no"), ("Esquece tudo.", "almost"), ("Pode apagar.", "other")]
        {
            assert_eq!(said(&acts[7], text), right, "{text}");
        }
    }
}
