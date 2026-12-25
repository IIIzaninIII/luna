//! What needs no model: whole sentences, and only the ones with a single meaning. The answer is immediate.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Value, json};

use crate::llm::Call;

/// Lower case, no accents, no punctuation.
pub fn plain(text: &str) -> String {
    let letter = |c| match c {
        'à'..='å' => 'a',
        'ç' => 'c',
        'è'..='ë' => 'e',
        'ì'..='ï' => 'i',
        'ñ' => 'n',
        'ò'..='ö' => 'o',
        'ù'..='ü' => 'u',
        'a'..='z' | '0'..='9' | '%' => c,
        _ => ' ',
    };
    // an accent may also come after its letter
    let text = text.to_lowercase();
    let letters: String = text.chars().filter(|c| !('\u{300}'..='\u{36f}').contains(c)).map(letter).collect();
    letters.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The number, in digits or, as the engine writes the small ones, in words, up to a hundred.
pub fn number(said: &str) -> Option<u32> {
    const ONES: [&str; 20] = [
        "zero", "um", "dois", "tres", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze", "treze",
        "quatorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove",
    ];
    const TENS: [&str; 8] = ["vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"];
    let find = |list: &[&str], word: &str| list.iter().position(|w| *w == word).map(|i| i as u32);
    let tens = |word: &str| find(&TENS, word).map(|i| 20 + 10 * i);
    if let Ok(n) = said.parse() {
        return Some(n);
    }
    let said = if said == "catorze" { "quatorze" } else { said };
    match said.split_once(" e ") {
        Some((ten, one)) => Some(tens(ten)? + find(&ONES, one).filter(|n| (1..10).contains(n))?),
        None if said == "cem" => Some(100),
        None => find(&ONES, said).or_else(|| tens(said)),
    }
}

/// The sentence, the tool and what it is asked.
static SENTENCES: LazyLock<Vec<(Regex, &str, Value)>> = LazyLock::new(|| {
    let list = [
        ("(me )?(diz|diga|fala) (as horas|a hora)|que horas sao( agora)?", "datetime", json!({"what": "time"})),
        ("que (dia|data) e hoje|hoje e que dia", "datetime", json!({"what": "date"})),
        ("(hoje e )?que dia da semana( e hoje)?|hoje e que dia da semana", "datetime", json!({"what": "weekday"})),
        ("(aumenta|aumente|sobe) (o )?(som|volume)|mais alto", "volume", json!({"action": "up"})),
        ("(abaixa|abaixe|diminui|diminua) (o )?(som|volume)|mais baixo", "volume", json!({"action": "down"})),
        ("(tira|desliga) o som|deixa (no )?mudo", "volume", json!({"action": "mute"})),
        ("(volta|liga) o som", "volume", json!({"action": "unmute"})),
        (
            "((coloca|bota|poe|deixa) )?(o )?volume ((em|para|pra|a) )?(?<percent>.+?)( ?%| por cento)?",
            "volume",
            json!({"action": "set"}),
        ),
        ("pausa|(pausa|pause|pausar) (a )?musica", "media", json!({"action": "pause"})),
        ("despausa|(continua|volta) a musica", "media", json!({"action": "play"})),
        ("proxima( musica)?|(pula|passa) (essa|esta)( musica)?", "media", json!({"action": "next"})),
        ("(volta (pra|para) )?(a )?musica anterior", "media", json!({"action": "previous"})),
        ("(quais sao )?(os )?meus lembretes", "list_reminders", json!({})),
    ];
    list.into_iter().map(|(p, tool, args)| (Regex::new(&format!("^({p})$")).unwrap(), tool, args)).collect()
});

/// The sentence with no "luna" or "por favor" around it.
fn asked(text: &str) -> String {
    let said = plain(text);
    let mut said = said.as_str();
    for polite in ["luna", "por favor"] {
        said = said.strip_prefix(polite).and_then(|s| s.strip_prefix(' ')).unwrap_or(said);
        said = said.strip_suffix(polite).and_then(|s| s.strip_suffix(' ')).unwrap_or(said);
    }
    said.into()
}

pub fn find(text: &str) -> Option<Call> {
    let said = asked(text);
    let (found, (_, tool, args)) = SENTENCES.iter().find_map(|s| s.0.captures(&said).map(|c| (c, s)))?;
    let mut args = args.clone();
    if let Some(percent) = found.name("percent") {
        args["percent"] = number(percent.as_str()).filter(|n| *n <= 100)?.into();
    }
    Some((tool.to_string(), args))
}

/// What is clear only because of the last answer: "tá muito alto", when it was about the volume. In `before`, all that was
/// said. The model often takes such a remark for the TV.
pub fn after(before: &[Value], text: &str) -> Option<Call> {
    static LEVEL: LazyLock<Regex> = LazyLock::new(|| {
        let is = "(mas )?(ainda )?(ta|esta|ficou|continua) (ainda )?(muito |bem |meio |um pouco )?";
        Regex::new(&format!("^{is}(alto|(?<low>baixo))( demais| ainda)?$")).unwrap()
    });
    if !before.iter().rev().take_while(|m| m["role"] != "user").any(|m| m["name"] == "volume") {
        return None;
    }
    let said = asked(text);
    let action = if LEVEL.captures(&said)?.name("low").is_some() { "up" } else { "down" };
    Some(("volume".into(), json!({"action": action})))
}

/// "O que você sabe fazer?". The model would answer with every tool it was told about, the ones that do not work yet too.
pub fn about(text: &str) -> bool {
    static ABOUT: LazyLock<Regex> = LazyLock::new(|| {
        let what = "(o )?que (e que )?voce (ja )?((sabe|pode|consegue) fazer|faz)";
        Regex::new(&format!("^((e|entao) )?({what}|quais sao (as )?suas funcoes)$")).unwrap()
    });
    ABOUT.is_match(&asked(text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::talk;

    #[test]
    fn numbers() {
        for (said, n) in [("30", 30), ("sete", 7), ("quinze", 15), ("cinquenta", 50), ("trinta e cinco", 35), ("cem", 100)] {
            assert_eq!(number(said), Some(n), "{said}");
        }
        for said in ["", "e", "trinta e", "trinta e zero", "trinta e doze", "dois e um", "muito", "-3"] {
            assert_eq!(number(said), None, "{said}");
        }
    }

    #[test]
    fn what_it_can_do() {
        for text in ["O que você sabe fazer?", "Luna, o que é que você faz?", "Então o que você pode fazer?"] {
            assert!(about(text), "{text}");
        }
        for text in ["O que você sabe fazer com ovo?", "O que você faz amanhã?", "Você pode fazer?", "O que eu posso fazer?"] {
            assert!(!about(text), "{text}");
        }
    }

    #[test]
    fn what_the_last_answer_explains() {
        let said = |tool: &str| {
            let call = (tool.to_string(), json!({}));
            [vec![talk::user("Oi.")], talk::called(&[call], &["Tá.".into()], ""), vec![talk::luna("Tá.")]].concat()
        };
        let volume = |action: &str| Some(("volume".to_string(), json!({"action": action})));
        for text in ["Tá muito alto.", "Ainda está alto, Luna.", "Ficou alto demais!"] {
            assert_eq!(after(&said("volume"), text), volume("down"), "{text}");
        }
        for text in ["Tá baixo.", "Mas ainda tá muito baixo.", "Continua baixo ainda."] {
            assert_eq!(after(&said("volume"), text), volume("up"), "{text}");
        }
        for text in ["Não tá alto.", "O preço tá muito alto.", "Tá muito alto o dólar.", "Tá bom.", "Alto."] {
            assert_eq!(after(&said("volume"), text), None, "{text}");
        }
        // the volume has to be the last thing it was about
        let other = [said("volume"), vec![talk::user("Conta uma curiosidade."), talk::luna("O polvo tem três corações.")]].concat();
        for before in [vec![], said("datetime"), other] {
            assert_eq!(after(&before, "Tá muito alto."), None);
        }
    }

    #[test]
    fn whole_sentences_with_a_single_meaning() {
        let volume = |args: Value| Some(("volume".to_string(), args));
        assert_eq!(find("Volume em 30%."), volume(json!({"action": "set", "percent": 30})));
        assert_eq!(find("Põe o volume em sete, por favor."), volume(json!({"action": "set", "percent": 7})));
        assert_eq!(find("Volume trinta e cinco por cento."), volume(json!({"action": "set", "percent": 35})));
        assert_eq!(find("Luna, mais alto!"), volume(json!({"action": "up"})));
        assert_eq!(find("Que horas são agora?"), Some(("datetime".into(), json!({"what": "time"}))));
        for other in ["", "Luna.", "Volume.", "Volume em 300.", "Volume do carro.", "Que horas são em Tóquio?", "Não abaixa o volume."] {
            assert_eq!(find(other), None, "{other}");
        }
    }
}
