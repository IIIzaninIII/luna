//! What needs no model: whole sentences, and only the ones with a single meaning. The answer is immediate.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Value, json};

use crate::llm::Call;
use crate::tools::{self, apps};
pub use luna_common::text::plain;

/// The number, in digits or, as the engine writes the small ones, in words, up to a hundred.
pub fn number(said: &str) -> Option<u32> {
    const ONES: [&str; 20] = [
        "zero",
        "um",
        "dois",
        "tres",
        "quatro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
        "dez",
        "onze",
        "doze",
        "treze",
        "quatorze",
        "quinze",
        "dezesseis",
        "dezessete",
        "dezoito",
        "dezenove",
    ];
    const TENS: [&str; 8] = ["vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"];
    let find = |list: &[&str], word: &str| list.iter().position(|w| *w == word).map(|i| i as u32);
    let tens = |word: &str| find(&TENS, word).map(|i| 20 + 10 * i);
    if let Ok(n) = said.parse() {
        return Some(n);
    }
    let said = match said {
        "catorze" => "quatorze",
        "uma" => "um",
        "duas" => "dois",
        _ => said,
    };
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
        (
            "pausa|(pausa|pause|pausar|para|pare) (a |essa )?musica|(pausa|pause) (isso|o video|o som)",
            "media",
            json!({"action": "pause"}),
        ),
        ("despausa|(continua|continue|despausa|volta) (a |com a )musica", "media", json!({"action": "play"})),
        ("proxima( musica)?|(pula|passa) (essa|esta)( musica)?", "media", json!({"action": "next"})),
        ("(toca|toque|coloca|bota|poe) outra( musica)?( dess[ea] (album|disco|playlist))?", "media", json!({"action": "next"})),
        ("(volta (pra|para) )?(a )?musica anterior", "media", json!({"action": "previous"})),
        (
            "(toca|toque|coloca|bota|poe) (as )?(minhas )?(musicas )?(curtidas|favoritas|que eu curti)",
            "play_music",
            json!({"query": "", "kind": "liked"}),
        ),
        (
            "(toca|toque|coloca|bota|poe) (o )?(album|disco) (inteiro |todo )?d(ess|est)a (musica|faixa|cancao)",
            "play_music",
            json!({"query": "", "kind": "album"}),
        ),
        (
            "(toca|toque|coloca|bota|poe) as (musicas )?que eu mais (ouco|escuto)",
            "play_music",
            json!({"query": "", "kind": "top"}),
        ),
        ("(curte|curtir) (a |ess[ae] |est[ae] )?(musica|faixa)|curte ess[ae]", "spotify", json!({"action": "like"})),
        ("(liga|ativa) (o modo |a ordem |o )?aleatori[ao]", "spotify", json!({"action": "shuffle_on"})),
        ("(desliga|desativa) (o modo |a ordem |o )?aleatori[ao]", "spotify", json!({"action": "shuffle_off"})),
        ("qual (e )?a proxima (musica( da fila)?|da fila)", "spotify", json!({"action": "next_up"})),
        ("(avanca|adianta) (?<amount>.+)", "spotify", json!({"action": "forward"})),
        ("volta (?<amount2>.+ (segundos|minutos?))", "spotify", json!({"action": "back"})),
        ("volta (pro|para o|ao) (comeco|inicio) da musica", "spotify", json!({"action": "restart"})),
        (
            "(que musica (e (essa|esta)|(ta|esta) tocando)|qual (e )?((o nome )?d?(a|essa|esta) musica))( que (ta|esta) tocando)?\
             |o que (e que )?(ta|esta) tocando",
            "media",
            json!({"action": "info"}),
        ),
        (
            "(quais sao )?(os )?meus lembretes|quanto (tempo )?falta (pro|para o|do|no) timer( acabar)?",
            "list_reminders",
            json!({}),
        ),
        ("(cancela|cancele|para|tira) o timer", "cancel_reminder", json!({"which": "timer"})),
        // none of these does it: Luna asks before
        ("(desliga|desligue|desligar) o (computador|pc)( agora)?", "power", json!({"action": "off"})),
        ("(reinicia|reinicie|reiniciar) o (computador|pc)( agora)?", "power", json!({"action": "restart"})),
        ("(suspende|suspenda|suspender) o (computador|pc)( agora)?", "power", json!({"action": "sleep"})),
        ("(fecha|feche) (tudo|todos os programas)", "close_app", json!({"name": "todos"})),
        (
            "(cancela|cancele) o desligamento|nao desliga( mais)? o computador",
            "cancel_reminder",
            json!({"which": "desligamento"}),
        ),
        (
            "((coloca|bota|poe|cria|marca|faz|liga) )?(um )?(timer|temporizador) (de|pra|para|em) (?<time>.+)\
             |(me )?avis[ae] (daqui a|em) (?<time2>.+)",
            "timer",
            json!({}),
        ),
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
    if let Some((track, true)) = of_this_album(&said) {
        return Some(("play_music".into(), json!({"query": "", "kind": "album", "track": track})));
    }
    if any_of_an_album(&said).is_some_and(|a| a.0.is_empty()) {
        return play(text);
    }
    if let Some((_, mine)) = anybody(&said).filter(|_| !said.contains("na fila")) {
        return Some(("play_music".into(), json!({"query": "", "kind": if mine { "for_me" } else { "any" }})));
    }
    if let Some((many, mine)) = anybody(&said) {
        let action = if mine { "queue_for_me" } else { "queue_any" };
        return Some(("spotify".into(), json!({"action": action, "amount": many})));
    }
    if WHOLE_VOLUME.is_match(&said)
        && let Some((action, percent)) = level(&said)
    {
        return Some(("volume".into(), json!({"action": action, "percent": percent})));
    }
    let (found, (_, tool, args)) = SENTENCES.iter().find_map(|s| s.0.captures(&said).map(|c| (c, s)))?;
    let mut args = args.clone();
    if let Some(percent) = found.name("percent") {
        args["percent"] = number(percent.as_str()).filter(|n| *n <= 100)?.into();
    }
    if let Some(amount) = found.name("amount").or(found.name("amount2")) {
        args["amount"] = tools::length(amount.as_str())?.into();
    }
    if let Some(time) = found.name("time").or(found.name("time2")) {
        let seconds = tools::length(time.as_str())?;
        for (unit, n) in [("hours", seconds / 3600), ("minutes", seconds / 60 % 60), ("seconds", seconds % 60)] {
            if n > 0 {
                args[unit] = n.into();
            }
        }
    }
    Some((tool.to_string(), args))
}

const LOUDER: &str = "aument(a|e|ar|o)|sobe|suba|subir";
const LOWER: &str = "abaix(a|e|ar|o)|baix(a|e|ar)|reduz(a|ir)?|diminu(i|a|ir|iu|o)";

/// "Diminui o volume em 20%", and of nothing but the computer.
static WHOLE_VOLUME: LazyLock<Regex> = LazyLock::new(|| {
    let much = r"(em |para |pra |ate |uns |por )?(\d+|[a-z]+( e [a-z]+)?)( ?%| por cento)?";
    Regex::new(&format!("^({LOUDER}|{LOWER}) (o )?(som|volume) {much}$")).unwrap()
});

/// What was said of a volume that goes up or down: "em 80%" is how much, and "para 80%" is where to. None if there is more
/// than one, or no number.
fn level(said: &str) -> Option<(&'static str, u32)> {
    static MOVE: LazyLock<Regex> = LazyLock::new(|| Regex::new(&format!(r"\b((?<up>{LOUDER})|{LOWER})\b")).unwrap());
    static MUCH: LazyLock<Regex> = LazyLock::new(|| {
        let word = r"(\b(?<how>em|para|pra|ate|uns|por) )?";
        let unit = r"(?<unit> ?%| por cento| (minuto|segundo|hora)s?\b)?";
        Regex::new(&format!(r"{word}\b(?<n>\d+|[a-z]+ e [a-z]+|[a-z]+){unit}")).unwrap()
    });
    let mut moves = MOVE.captures_iter(said);
    let up = moves.next()?.name("up").is_some();
    // "por cento" has no number of its own
    let mut found = MUCH.captures_iter(said).filter_map(|c| {
        let unit = c.name("unit").map_or("", |u| u.as_str().trim());
        // "um" is said of everything
        let sure =
            c.name("how").is_some() || ["%", "por cento"].contains(&unit) || c["n"].starts_with(|c: char| c.is_ascii_digit());
        let n = number(&c["n"]).filter(|n| *n <= 100 && sure && (unit.is_empty() || ["%", "por cento"].contains(&unit)))?;
        Some((c.name("how").is_some_and(|h| ["para", "pra", "ate"].contains(&h.as_str())), n))
    });
    let (to, n) = found.next()?;
    if moves.next().is_some() || found.next().is_some() {
        return None;
    }
    Some((
        if to {
            "set"
        } else if up {
            "up"
        } else {
            "down"
        },
        n,
    ))
}

/// "Abaixa o Spotify no Windows": Spotify has a volume of its own, and Windows has another for it.
fn is_in_the_mixer(said: &str) -> bool {
    static MIXER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b([nd]o|pelo) (windows|mixer)\b").unwrap());
    // two requests: "abaixa o Spotify e o som do Windows"
    static BOTH: LazyLock<Regex> = LazyLock::new(|| {
        let what = "((som|volume) )?(geral )?([nd]?o )?(windows|spotify)";
        Regex::new(&format!(r"\be (tambem )?([nd]?o )?{what}\b|\be ({LOUDER}|{LOWER})\b")).unwrap()
    });
    said.split(' ').any(|w| w == "spotify") && MIXER.is_match(said) && !BOTH.is_match(said)
}

/// The model mixes up how much and where to, and which of the two volumes of Spotify.
pub fn right_volume(text: &str, (tool, args): &mut Call) {
    if is_in_the_mixer(&asked(text)) {
        let action = match args["action"].as_str().unwrap_or_default() {
            "volume" if tool == "spotify" => "set",
            "volume_up" if tool == "spotify" => "up",
            "volume_down" if tool == "spotify" => "down",
            action if tool == "volume" => action,
            _ => return,
        };
        let percent = args[if tool == "volume" { "percent" } else { "amount" }].clone();
        *args = json!({"action": action, "percent": percent, "program": "Spotify", "mixer": true});
        *tool = "volume".into();
    }
    let (key, names) = match tool.as_str() {
        "volume" => ("percent", ["set", "up", "down"]),
        "spotify" => ("amount", ["volume", "volume_up", "volume_down"]),
        _ => return,
    };
    if !names.iter().any(|n| args["action"] == *n) {
        return;
    }
    if let Some((action, n)) = level(&asked(text)) {
        let i = ["set", "up", "down"].iter().position(|a| *a == action).unwrap_or(0);
        args["action"] = names[i].into();
        args[key] = n.into();
    }
}

/// "Abre o Chrome" or "fecha o Chrome", when there is only one program that it can be.
pub fn program<'a>(text: &str, names: impl Iterator<Item = &'a str> + Clone) -> Option<Call> {
    static PROGRAM: LazyLock<Regex> =
        LazyLock::new(|| Regex::new("^((?<open>abre|abra|abrir)|fecha|feche|fechar) ((o|a|os|as) )?(?<name>.+)$").unwrap());
    let said = asked(text);
    let found = PROGRAM.captures(&said)?;
    let i = apps::pick(names.clone(), &found["name"])?;
    let tool = if found.name("open").is_some() { "open_app" } else { "close_app" };
    Some((tool.into(), json!({"name": names.clone().nth(i)?})))
}

/// "Toca Gal Costa", for when there is no model, or it does not do it: when it does, it also corrects what was heard wrong.
pub fn play(text: &str) -> Option<Call> {
    static PLAY: LazyLock<Regex> = LazyLock::new(|| {
        let what = "(?<song>(a )?musica )|(?<album>(o )?(album|disco) (d[aeo] )?)|(?<podcast>(o )?(ultimo episodio d[aeo] |podcast )(podcast )?(d[aeo] )?)|(?<playlist>(a |uma |minha |a minha )?playlist (d[aeo] |pra |para )?)\
                    |(?<artist>(alguma coisa|(umas |as )?musicas?) d[aeo]s? )|(?<style>uns |umas |um |uma |algo |alguma coisa )";
        Regex::new(&format!(
            "^(toca[mr]?|toque|talk( at)?|(?<top>top)|(bota|coloca|poe) (pra|para) tocar|(eu )?quero ouvir) (({what})?(?<query>.+))$"
        ))
        .unwrap()
    });
    // only the conversation says which one it is
    static WHICH: LazyLock<Regex> = LazyLock::new(|| {
        let this = "(ess|est|aquel|outr)[aeo]s?|isso|a (mesma|primeira|segunda|terceira|quarta|quinta|proxima|anterior)";
        let any =
            "um|uma|algo|alguma coisa|qualquer( uma| coisa)?|(a |uma )?musica|ai|de novo|mais( uma)?( vez)?|mais (alto|baixo)";
        let more = "( (musica|faixa|ai|agora|de novo|d[eo]|mesm[ao]|album|disco))*";
        // what else is done with "tocar"
        let thing =
            "bola|campainha|telefone|celular|interfone|sino|sirene|alarme|buzina|barco|vida|violao|guitarra|piano|bateria";
        let other = format!("((a|o|um|uma) )?({thing})( .*)?|(n[ao]s?|nel[ae]s?|nisso|em|aqui|pra|pro|para)( .*)?");
        let one = format!("({this}|(a )?{FROM_END}){more}( que .+)?|({any}){more}|{other}");
        Regex::new(&format!(r"^({one})$|\b(del[ae]|dess[ae]|dest[ae])s?\b")).unwrap()
    });
    static TRACK: LazyLock<Regex> = LazyLock::new(|| {
        let which = format!("({FROM_END}|(?<which>[a-z]+))( (musica|faixa|cancao))?");
        Regex::new(&format!("^(toca|toque|coloca|bota|poe) (a )?{which} do (album|disco) (?<query>.+)$")).unwrap()
    });
    if let Some((track, _)) = of_this_album(&asked(text)) {
        return Some(("play_music".into(), json!({"query": "", "kind": "album", "track": track})));
    }
    let said = asked(text);
    if let Some(found) = TRACK.captures(&said) {
        let track = match found.name("which") {
            Some(which) => order(which.as_str())?,
            None => from_end(&found),
        };
        return Some(("play_music".into(), json!({"query": &found["query"], "kind": "album", "track": track})));
    }
    let found = PLAY.captures(&said)?;
    if let Some((name, of)) = any_of_an_album(&said) {
        let kind = if of { "album_of" } else { "album" };
        return Some(("play_music".into(), json!({"query": name, "kind": kind, "random": true})));
    }
    if let Some((kind, who)) = of_somebody(&said) {
        return Some(("play_music".into(), json!({"query": who, "kind": kind})));
    }
    let kind =
        ["song", "album", "podcast", "playlist", "artist", "style"].into_iter().find(|k| found.name(k).is_some()).unwrap_or("");
    // "Top!" is something that people say
    if WHICH.is_match(&found["query"]) || found.name("top").is_some() && ["", "style"].contains(&kind) {
        return None;
    }
    Some(("play_music".into(), json!({"query": &found["query"], "kind": kind})))
}

/// "Última", "penúltima", "ante-antepenúltima", "a antes da última".
const FROM_END: &str = "(?<ante>(ant[ei]s?( d[ae])? ?)*)(?<pen>pen ?)?ultima";

/// Which one it is: -1 is the last. Each "ante" is one more.
fn from_end(found: &regex::Captures) -> i64 {
    -1 - found.name("pen").is_some() as i64 - found["ante"].matches("ant").count() as i64
}

/// "Terceira" is 3.
fn order(word: &str) -> Option<i64> {
    const ORDER: [&str; 10] =
        ["primeira", "segunda", "terceira", "quarta", "quinta", "sexta", "setima", "oitava", "nona", "decima"];
    ORDER.iter().position(|w| *w == word).map(|i| i as i64 + 1)
}

/// "Toca a penúltima", "a quinta música desse álbum": which track of the album that is playing, and whether it can be nothing
/// else. "A quinta música" may also be one of those that Luna has just named.
fn of_this_album(said: &str) -> Option<(i64, bool)> {
    static HERE: LazyLock<Regex> = LazyLock::new(|| {
        let which = format!("({FROM_END}|faixa (numero )?(?<number>.+?)|(?<which>[a-z]+))(?<song> (musica|faixa|cancao))?");
        let now = "atual|de agora|que .*(tocando|ouvindo|escutando)";
        let album = format!("(?<album> (do|d?esse|d?este) (mesmo )?(album|disco)( ({now}))?)?");
        Regex::new(&format!("^(toca|toque|coloca|bota|poe) (a )?{which}{album}$")).unwrap()
    });
    let found = HERE.captures(said)?;
    let (song, album) = (found.name("song").is_some(), found.name("album").is_some());
    if let Some(n) = found.name("number") {
        return number(n.as_str()).filter(|n| *n > 0).map(|n| (n as i64, true));
    }
    let (track, clear) = match found.name("which") {
        Some(which) => (order(which.as_str())?, false),
        None => (from_end(&found), from_end(&found) < -1),
    };
    (clear || song || album).then_some((track, clear || album))
}

/// "Uma desconhecida de Fulano", "a última música de Fulano": the kind, and whose.
fn of_somebody(said: &str) -> Option<(&'static str, &str)> {
    static WHO: LazyLock<Regex> = LazyLock::new(|| {
        let song = "(musica|faixa|cancao)";
        let rare = "(desconhecid[ao]|(pouco|menos|nao muito) conhecid[ao]|rar[ao]|lado b)";
        let newest = format!("((ultima|nova) {song}|{song} (mais )?(nova|recente)|mais (nova|recente))");
        Regex::new(&format!(r"\b((?<rare>{rare})( {song})?|{newest}) d(e|[ao]s?) (?<who>.+)$")).unwrap()
    });
    let found = WHO.captures(said)?;
    let who = found.name("who")?.as_str();
    let list = ["album", "disco", "playlist", "lista", "fila"].contains(&who.split(' ').next()?);
    (!list).then_some((if found.name("rare").is_some() { "rare" } else { "newest" }, who))
}

/// "Uma música do álbum X", "uma aleatória do disco da Vento": the name, if it was said, and whether it may be of a song that
/// is in it.
fn any_of_an_album(said: &str) -> Option<(&str, bool)> {
    static ANY: LazyLock<Regex> = LazyLock::new(|| {
        let any = "(uma|alguma|qualquer) (outra )?((musica|faixa|cancao)( (aleatoria|qualquer)( uma)?)?|aleatoria|qualquer)";
        let of = "(d[aeo]s?|que tem|onde (tem|ta|esta)|em que (tem|ta|esta))( a)?( (musica|faixa|cancao))?";
        let now = "atual|de agora|que .*(tocando|ouvindo|escutando)";
        let name = format!("( ({now})|(?<of> {of})? (?<name>.+))?");
        Regex::new(&format!(r"\b{any} [dn](o|esse|este) (mesmo )?(album|disco){name}$")).unwrap()
    });
    let found = ANY.captures(said)?;
    Some((found.name("name").map_or("", |n| n.as_str()), found.name("of").is_some()))
}

/// "Uma do Fulano", "outra dela": who, or nothing if it was not said again.
fn one_of(said: &str) -> Option<&str> {
    static ONE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b(uma|outra|mais uma)( (musica|cancao))? (del[ae]s?|(de|d[aeo]s?) (?<who>.+))$").unwrap()
    });
    Some(ONE.captures(said)?.name("who").map_or("", |w| w.as_str()))
}

/// "O álbum Rio Claro", and not the one of some song.
fn names_an_album(said: &str) -> bool {
    static NAMED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b(album|disco) (?<name>.+)$").unwrap());
    static OF: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(de|d[aeo]s?|que|onde|em que|com|inteiro|todo) |\b(musica|faixa|cancao)\b").unwrap());
    NAMED.captures(said).is_some_and(|f| !OF.is_match(&f["name"]))
}

/// "O álbum da Vento", which is not the song.
fn is_of_an_album(said: &str) -> bool {
    static WHOLE: LazyLock<Regex> = LazyLock::new(|| {
        let of = "(d[aeo]s?|que tem|onde (tem|ta|esta)|em que (tem|ta|esta))";
        Regex::new(&format!("^(toca|toque|coloca|bota|poe|quero ouvir)( (pra|para) mim)? (o )?(album|disco) {of} ")).unwrap()
    });
    WHOLE.is_match(said)
}

/// "Põe uma música que eu vou gostar na fila", or "toca uma aleatória", with nobody named: how many, and whether it is for the
/// taste of the user.
fn anybody(said: &str) -> Option<(u32, bool)> {
    static ANY: LazyLock<Regex> = LazyLock::new(|| {
        let put = "(toca|toque|quero ouvir|coloca|coloque|bota|bote|poe|ponha|adiciona|adicione)";
        let any = "aleatorias?|qualquer|quaisquer|surpresa";
        let like = "que (voce ach[ae] que )?(eu )?(vou|va|possa|posso|iria|ia) (gostar|curtir)";
        let song = format!("(musicas?|faixas?)( ({any}))?( (do|no) spotify)?(?<like> {like})?");
        Regex::new(&format!(
            "^{put} (na fila )?((uns|umas) )?((?<n>[a-z]+|\\d+) )?(outras? )?(?<what>{song}|{any})( (pra|para) (mim|tocar))?( na fila)?( (pra|para) mim)?$"
        ))
        .unwrap()
    });
    let found = ANY.captures(said)?;
    // "uma música na fila" may be a question that the model has to ask
    if ["musica", "musicas", "faixa", "faixas"].contains(&&found["what"]) {
        return None;
    }
    let many = match found.name("n").map(|n| n.as_str()) {
        // "umas músicas"
        None if found["what"].starts_with("musicas") || found["what"].starts_with("faixas") => Some(5),
        None | Some("alguma") => Some(1),
        Some("umas" | "algumas" | "varias") => Some(5),
        Some(n) => number(n).filter(|n| *n > 0),
    };
    Some((many?, found.name("like").is_some()))
}

/// "Põe o álbum X inteiro na fila": X.
fn queued_album(said: &str) -> Option<&str> {
    static ALBUM: LazyLock<Regex> = LazyLock::new(|| {
        let put = "coloc(a|ar|o|ou)|coloque|bot(a|ar|e|ou)|poe|por|ponha|adicion(a|ar|e|ou)";
        let whole = "(todo|inteiro|completo)";
        Regex::new(&format!(
            r"\b({put}) (tambem )?((o|um|esse|este) )?({whole} )?(o )?(album|disco)( {whole})?( d[aeo])?(?<name>( [a-z0-9]+)*?)( {whole})? na fila\b"
        ))
        .unwrap()
    });
    let found = ALBUM.captures(said)?;
    Some(found.name("name")?.as_str().trim())
}

/// What the model asks for by heart, and gets wrong.
pub fn for_spotify_to_know(text: &str, call: &mut Call) {
    count_from_end(text, call);
    let (tool, args) = call;
    let said = asked(text);
    if tool == "spotify"
        && args["action"] == "queue"
        && let Some(name) = queued_album(&said)
    {
        // it chose a song with that name
        *args = json!({"action": "queue_album", "query": name});
        return;
    }
    let kind = args["kind"].as_str().unwrap_or_default().to_string();
    let kind = kind.as_str();
    if tool == "play_music"
        && let Some((name, of)) = any_of_an_album(&said)
        && ["song", "album", "album_of", ""].contains(&kind)
    {
        // a song that it chose by itself, or the one that was said
        let (query, kind) = match kind {
            "song" if of => (args["query"].clone(), "album_of"),
            "song" => (name.into(), "album"),
            "album_of" if of => (args["query"].clone(), "album_of"),
            _ => (args["query"].clone(), "album"),
        };
        *args = json!({"query": query, "kind": kind, "random": true});
        return;
    }
    // "outra das minhas curtidas" is not the first one again
    static DRAW: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b(aleatori[ao]s?|aleatoriamente|qualquer|quaisquer|embaralhad[ao]s?|fora de ordem|uma|alguma|outra)\b")
            .unwrap()
    });
    if tool == "play_music" && ["liked", "top"].contains(&kind) && DRAW.is_match(&said) {
        args["random"] = true.into();
        return;
    }
    // a playlist is only for who asks for one
    let list = said.split(' ').any(|w| ["playlist", "playlists", "lista", "minha", "meu"].contains(&w));
    if tool == "play_music" && (kind == "playlist" && !list || kind == "style" && said.contains("playlist")) {
        args["kind"] = if list { "playlist" } else { "style" }.into();
        return;
    }
    if tool == "play_music" && kind == "album_of" && args["query"] != "" && names_an_album(&said) {
        args["kind"] = "album".into();
        return;
    }
    let of_them = one_of(&said).is_some_and(|who| args["query"].as_str().is_some_and(|q| who.is_empty() || plain(q) == who));
    if tool == "play_music" && ["song", "rare", "any", "for_me"].contains(&kind) && args["query"] != "" && of_them {
        args["kind"] = "artist".into();
        return;
    }
    if tool == "play_music" && kind == "song" && is_of_an_album(&said) {
        args["kind"] = "album_of".into();
        return;
    }
    let Some((kind, who)) = of_somebody(&said).filter(|_| tool == "play_music") else { return };
    if ["album", "album_of", "playlist", "podcast"].contains(&kind) {
        return;
    }
    // it writes the name of an artist better than who heard it, and makes up the name of the song
    let query =
        if ["artist", "rare", "newest"].iter().any(|k| args["kind"] == *k) { args["query"].clone() } else { who.into() };
    *args = json!({"query": query, "kind": kind});
}

/// "A última do álbum" is for Spotify to count: the model does it by heart, and it may be another edition.
fn count_from_end(text: &str, (tool, args): &mut Call) {
    static LAST: LazyLock<Regex> = LazyLock::new(|| {
        // "duas antes da última" is for the model, and "da última vez" is not a song
        let other = "(?<many>(duas|tres|quatro|cinco|[2-9]) ((musicas|faixas) )?)?";
        let of = r"( (musica|faixa|cancao))?\b(?<vez> vez\b)?(?<album> d(o|esse|este|aquele)( [a-z]+)? (album|disco)\b)?";
        Regex::new(&format!(r"\b{other}{FROM_END}{of}")).unwrap()
    });
    if tool != "play_music" {
        return;
    }
    let said = plain(text);
    let Some(found) = LAST.captures(&said).filter(|f| f.name("many").or(f.name("vez")).is_none()) else { return };
    let numbered = args["track"].as_f64().is_some_and(|n| n != 0.0);
    if numbered || args["kind"] == "album" && found.name("album").is_some() {
        args["track"] = from_end(&found).into();
    }
}

/// While an alarm rings, what makes it stop.
pub fn stops(text: &str) -> bool {
    static STOP: LazyLock<Regex> = LazyLock::new(|| {
        let what = "(o |esse |este |a )?(alarme|timer|som|barulho|lembrete|isso)";
        let thanks = "ok|ta( bom)?|certo|obrigad[oa]|beleza|ja (vi|ouvi|sei|vou)|chega|silencio|quieta";
        Regex::new(&format!("^((ja )?(para|pare|parar|desliga|desligue|cancela|pode parar)( {what})?|{thanks})$")).unwrap()
    });
    STOP.is_match(&asked(text))
}

/// What is clear only because of the last answer: "tá muito alto", when it was about the volume. In `before`, all that was
/// said. The model often takes such a remark for the TV.
pub fn after(before: &[Value], text: &str) -> Option<Call> {
    static LEVEL: LazyLock<Regex> = LazyLock::new(|| {
        let is = "(mas )?(ainda )?(ta|esta|ficou|continua) (ainda )?(muito |bem |meio |um pouco )?";
        Regex::new(&format!("^{is}(alto|(?<low>baixo))( demais| ainda)?$")).unwrap()
    });
    let last = || before.iter().rev().take_while(|m| m["role"] != "user");
    if !last().any(|m| m["name"] == "volume") {
        return None;
    }
    let said = asked(text);
    let action = if LEVEL.captures(&said)?.name("low").is_some() { "up" } else { "down" };
    let mut args = json!({"action": action});
    // the one that it was about
    let calls = last().filter_map(|m| m["tool_calls"].as_array()).flatten().map(|c| &c["function"]);
    let volume = calls.filter(|f| f["name"] == "volume").last();
    let old: Option<Value> = volume.and_then(|f| serde_json::from_str(f["arguments"].as_str()?).ok());
    if let Some(program) = old.as_ref().and_then(|o| o["program"].as_str()).filter(|p| !p.is_empty()) {
        args["program"] = program.into();
        if old.as_ref().is_some_and(|o| o["mixer"] == true) {
            args["mixer"] = true.into();
        }
    }
    Some(("volume".into(), args))
}

/// What is only about the memory. The rest of it needs the model, to know what the fact is.
pub fn memory(text: &str) -> Option<Call> {
    static MEMORY: LazyLock<[(Regex, &str, Value); 3]> = LazyLock::new(|| {
        let what =
            "(voce|vc) (ja )?(sabe|lembra|guardou|conhece)( tudo)? (sobre|de) mim|(tem|esta|ta) (guardado )?na (sua )?memoria";
        [
            (format!("(me )?((diz|fala|conta) )?(tudo )?o que (e que )?({what})"), "recall", json!({"about": ""})),
            ("(pode )?(esquece|esqueca) isso( que eu (disse|falei))?".into(), "forget", json!({"which": "last"})),
            (
                "(esquece|esqueca) tudo|(esquece|esqueca|apaga|apague) (tudo (o )?que (voce )?(sabe|guardou)( (sobre|de) mim)?|(toda )?a (sua )?memoria)".into(),
                "forget",
                json!({"which": "all"}),
            ),
        ]
        .map(|(p, tool, args)| (Regex::new(&format!("^({p})$")).unwrap(), tool, args))
    });
    let said = asked(text);
    MEMORY.iter().find(|m| m.0.is_match(&said)).map(|(_, tool, args)| (tool.to_string(), args.clone()))
}

/// "Lembra que eu tenho um gato": what is clearly to be kept, if the model does something else with it.
pub fn remember(text: &str) -> Option<Call> {
    static REMEMBER: LazyLock<Regex> = LazyLock::new(|| {
        let ask = "(lembr[ae]|guard[ae]|anot[ae]|não (se )?esque[cç][ae])( aí| isso)?( na memória)?";
        // "lembra que eu te falei dele" is a question, even with no mark of one
        Regex::new(&format!("(?i)^(ei,? )?(luna,? )?(por favor,? )?{ask}:? (de )?que (?<fact>[^?]+)$")).unwrap()
    });
    static TOLD: LazyLock<Regex> = LazyLock::new(|| Regex::new("^(eu )?(ja )?(te )?(falei|disse|contei|pedi)").unwrap());
    let found = REMEMBER.captures(text.trim())?;
    let fact = &found["fact"];
    (!TOLD.is_match(&plain(fact))).then(|| ("remember".into(), json!({"fact": fact, "subject": "user", "kind": "none"})))
}

/// Whether the user asks for something to be kept, in any way. Who only tells something gets an answer to it, and what
/// matters is kept later, with no word about it.
pub fn asks_to_keep(text: &str) -> bool {
    static KEEP: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b(lembr(a|e|ar)|guard(a|e|ar)|anot(a|e|ar)|memoriz(a|e|ar)|registr(a|e|ar)|esquec(a|e|er)|memoria)\b").unwrap()
    });
    KEEP.is_match(&plain(text))
}

/// Reading the memory is not keeping something in it.
pub fn right_memory(text: &str, call: &mut Call) {
    if let ("recall", Some(right)) = (call.0.as_str(), remember(text)) {
        *call = right;
    }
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
    fn who_asks_and_who_only_tells() {
        for text in ["Lembra que eu tenho asma.", "Eu moro em Rio Claro, guarda isso.", "Não esquece: eu sou canhoto.", "Põe na memória."] {
            assert!(asks_to_keep(text), "{text}");
        }
        for text in ["Eu trabalho numa padaria.", "Eu me lembro da minha avó.", "Eu guardo moedas antigas.", "Eu esqueci o casaco."] {
            assert!(!asks_to_keep(text), "{text}");
        }
    }

    #[test]
    fn what_is_to_be_kept() {
        for (text, right) in [
            ("Lembra que eu tenho asma.", "eu tenho asma."),
            ("Luna, guarda aí que a chave fica na gaveta.", "a chave fica na gaveta."),
            ("Não esquece que eu sou canhoto.", "eu sou canhoto."),
            ("Lembra que eu te falei do gato", ""),
            ("Lembra que dia é hoje?", ""),
            ("Me lembra que eu tenho prova.", ""),
            ("Lembra de comprar pão.", ""),
        ] {
            let mut call: Call = ("recall".into(), json!({}));
            right_memory(text, &mut call);
            assert_eq!(call.1["fact"].as_str().unwrap_or_default(), right, "{text}");
        }
    }

    #[test]
    fn the_memory() {
        for (text, right) in [
            ("O que você sabe sobre mim?", "recall "),
            ("Me fala tudo o que você sabe de mim.", "recall "),
            ("O que tem na sua memória?", "recall "),
            ("Esquece isso.", "forget last"),
            ("Luna, esquece tudo.", "forget all"),
            ("Esquece tudo que você sabe sobre mim.", "forget all"),
            ("Apaga a memória.", "forget all"),
            // it may be the reminders
            ("Apaga tudo.", ""),
            ("Esquece.", ""),
            ("Esquece, deixa pra lá.", ""),
            ("Esquece que eu gosto de samba.", ""),
            ("O que você sabe sobre samba?", ""),
        ] {
            let found = memory(text).map(|(tool, args)| {
                let of = |key: &str| args[key].as_str().unwrap_or_default().to_string();
                format!("{tool} {}{}", of("which"), of("about"))
            });
            assert_eq!(found.unwrap_or_default(), right, "{text}");
        }
    }

    #[test]
    fn the_last_of_an_album() {
        for (text, kind, track, right) in [
            ("Toca a última música do álbum Rio Claro.", "album", 13, -1),
            ("Quero ouvir a última do disco Rio Claro.", "album", 0, -1),
            ("Toca a penúltima faixa do álbum Rio Claro.", "album", 12, -2),
            // about the album of before
            ("E a última?", "album", 13, -1),
            ("Agora quero a antepenúltima.", "album", 12, -3),
            ("Toca ante-antepenúltima.", "album", 13, -4),
            ("E a ante ante-ante penúltima do disco?", "album", -2, -5),
            ("Errou, era a ante, antepenúltima.", "album", 13, -4),
            ("Toca a antes da última.", "album", 13, -2),
            ("Toca a que vem antes da penúltima do disco Rio Claro.", "album", 0, -3),
            ("Toca duas antes da última.", "album", -3, -3),
            ("Toca a terceira daquele álbum da última vez.", "album", 3, 3),
            ("Toca as duas últimas do álbum Rio Claro.", "album", -2, -2),
            ("Toca Última Dança, do álbum Rio Claro.", "album", 0, 0),
            ("Toca a terceira do último álbum da Gal Inventada.", "album", 3, 3),
            ("Toca a última música da Gal Inventada.", "song", 0, 0),
            ("Toca o álbum Rio Claro.", "album", 0, 0),
        ] {
            let mut call = ("play_music".to_string(), json!({"query": "x", "kind": kind, "track": track}));
            count_from_end(text, &mut call);
            assert_eq!(call.1["track"], right, "{text}");
        }
        let mut other = ("media".to_string(), json!({"action": "next"}));
        count_from_end("Toca a última do álbum Rio Claro.", &mut other);
        assert_eq!(other.1, json!({"action": "next"}));
    }

    #[test]
    fn how_much_and_where_to() {
        let volume = |action: &str, n: u32| Some(("volume".to_string(), json!({"action": action, "percent": n})));
        for (text, right) in [
            ("Diminui o volume em 80%.", volume("down", 80)),
            ("Diminui o volume para 80%.", volume("set", 80)),
            ("Aumenta o som pra trinta e cinco por cento.", volume("set", 35)),
            ("Aumenta o volume em dez.", volume("up", 10)),
            ("Abaixa o volume 20%.", volume("down", 20)),
            ("Abaixa o volume em cinco minutos.", None),
            ("Abaixa o volume do Papo em 20%.", None),
            ("Abaixa o volume para dormir.", None),
        ] {
            assert_eq!(find(text), right, "{text}");
        }
        let args = |action: &str, n: Value| json!({"action": action, "percent": n, "program": "Papo"});
        for (text, model, right) in [
            ("Diminuiu o volume do Papo em 80%.", args("set", json!(80)), args("down", json!(80))),
            ("Abaixa o Papo para vinte por cento.", args("down", json!(20)), args("set", json!(20))),
            ("Abaixa o Papo uns 20%.", args("down", json!(null)), args("down", json!(20))),
            // nothing to be sure of
            ("Deixa o Papo em 30%.", args("set", json!(30)), args("set", json!(30))),
            ("Abaixa o Papo em 20% e aumenta o som para 50%.", args("down", json!(20)), args("down", json!(20))),
            ("Abaixa o Papo pela metade.", args("down", json!(50)), args("down", json!(50))),
            ("Abaixa o Papo em 20%.", args("mute", json!(null)), args("mute", json!(null))),
        ] {
            let mut call = ("volume".to_string(), model);
            right_volume(text, &mut call);
            assert_eq!(call.1, right, "{text}");
        }
        let mixer = |action: &str, n: u32| json!({"action": action, "percent": n, "program": "Spotify", "mixer": true});
        let own = |action: &str, n: u32| ("spotify".to_string(), json!({"action": action, "amount": n}));
        for (text, model, right) in [
            ("Abaixa o Spotify no Windows para 40%.", own("volume_down", 40), ("volume".into(), mixer("set", 40))),
            ("Reduz o volume do Spotify do Windows em 30%.", own("volume", 30), ("volume".into(), mixer("down", 30))),
            ("No mixer, deixa o Spotify em 35%.", own("volume", 35), ("volume".into(), mixer("set", 35))),
            (
                "Põe o Spotify em 35% no Windows.",
                ("volume".into(), json!({"action": "set", "percent": 35})),
                ("volume".into(), mixer("set", 35)),
            ),
            ("Deixa o Spotify em 35%.", own("volume", 35), own("volume", 35)),
            ("Deixa o Spotify e o som do Windows em 35%.", own("volume", 35), own("volume", 35)),
            ("Curte essa no Spotify do Windows.", own("like", 0), own("like", 0)),
        ] {
            let mut call = model;
            right_volume(text, &mut call);
            assert_eq!(call, right, "{text}");
        }
        let mut call = ("spotify".to_string(), json!({"action": "volume_down", "amount": 40}));
        right_volume("Abaixa o Spotify para 40%.", &mut call);
        assert_eq!(call.1, json!({"action": "volume", "amount": 40}));
    }

    #[test]
    fn any_song_in_the_queue() {
        for (text, many) in [
            ("Bota uma aleatória na fila.", Some(1)),
            ("Põe na fila uma música que eu vá curtir.", Some(1)),
            ("Adiciona três músicas aleatórias do Spotify na fila.", Some(3)),
            ("Bota umas músicas que você acha que eu iria gostar na fila.", Some(5)),
            ("Põe algumas músicas quaisquer na fila.", Some(5)),
            ("Põe uma música na fila.", None),
            ("Põe uma música aleatória da Gal na fila.", None),
        ] {
            let action = if text.contains(" que ") { "queue_for_me" } else { "queue_any" };
            let right = many.map(|n| ("spotify".to_string(), json!({"action": action, "amount": n})));
            assert_eq!(find(text), right, "{text}");
        }
    }

    #[test]
    fn any_song_now() {
        for (text, kind) in [
            ("Põe uma música que eu vou gostar.", Some("for_me")),
            ("Bota uma música qualquer pra tocar.", Some("any")),
            ("Toca uma aleatória do Spotify.", None),
            ("Toca uma faixa aleatória do Spotify.", Some("any")),
            ("Toca uma música aleatória da Gal.", None),
            ("Toca uma música.", None),
        ] {
            let right = kind.map(|k| ("play_music".to_string(), json!({"query": "", "kind": k})));
            assert_eq!(find(text), right, "{text}");
        }
    }

    #[test]
    fn a_whole_album_in_the_queue() {
        for (text, album) in [
            ("Toca Vento e põe o álbum Rio Claro inteiro na fila.", Some("rio claro")),
            ("Coloca o disco todo da Gal Inventada na fila.", Some("gal inventada")),
            ("Bota esse álbum na fila.", Some("")),
            ("Põe na fila uma música do álbum Rio Claro.", None),
            ("Põe a última do álbum Rio Claro na fila.", None),
        ] {
            assert_eq!(queued_album(&asked(text)), album, "{text}");
            let one = json!({"action": "queue", "query": "Rio"});
            let mut call = ("spotify".to_string(), one.clone());
            for_spotify_to_know(text, &mut call);
            assert_eq!(call.1, album.map_or(one, |a| json!({"action": "queue_album", "query": a})), "{text}");
        }
    }

    #[test]
    fn any_song_of_an_album() {
        let call = |query: &str, kind: &str| ("play_music".to_string(), json!({"query": query, "kind": kind}));
        let any = |query: &str, kind: &str| ("play_music".to_string(), json!({"query": query, "kind": kind, "random": true}));
        for (text, model, right) in [
            ("Toca uma faixa qualquer do disco da Vento.", call("Vento, Gal", "song"), any("Vento, Gal", "album_of")),
            ("Toca uma música do álbum do Vento da Gal.", call("Rio Claro", "album"), any("Rio Claro", "album")),
            ("Quero uma aleatória do álbum Rio Claro.", call("Chuva, Gal", "song"), any("rio claro", "album")),
            ("Põe alguma música do álbum que tem a Vento.", call("Vento", "album_of"), any("Vento", "album_of")),
            // of an artist, only the model knows
            ("Toca uma música do álbum da Gal.", call("Gal", "artist"), call("Gal", "artist")),
            ("Toca uma qualquer do disco Rio Claro.", call("Rio Claro", "album_of"), any("Rio Claro", "album")),
            ("Toca o álbum Rio Claro da Gal.", call("Rio Claro Gal", "album_of"), call("Rio Claro Gal", "album")),
            ("Toca o álbum da música Vento.", call("Vento", "album_of"), call("Vento", "album_of")),
            ("Toca o disco inteiro da música Vento.", call("Vento", "album_of"), call("Vento", "album_of")),
            ("Bota uma da Gal.", call("Gal", "song"), call("Gal", "artist")),
            ("Mais uma dela.", call("Gal", "rare"), call("Gal", "artist")),
            ("Outra dela.", call("Gal", "any"), call("Gal", "artist")),
            ("Toca uma da Gal que pouca gente conhece.", call("Gal", "rare"), call("Gal", "rare")),
            ("Bota outra aleatória das curtidas.", call("", "liked"), any("", "liked")),
            ("Toca uma das que eu mais ouço.", call("", "top"), any("", "top")),
            ("Toca as minhas curtidas.", call("", "liked"), call("", "liked")),
            ("Toca um forró.", call("forró", "playlist"), call("forró", "style")),
            ("Toca uma playlist de forró.", call("forró", "style"), call("forró", "playlist")),
            ("Toca minha de treino.", call("treino", "playlist"), call("treino", "playlist")),
            ("Toca o álbum da Vento.", call("Vento", "song"), call("Vento", "album_of")),
            ("Toca o álbum da Gal.", call("Gal", "album"), call("Gal", "album")),
            ("Toca Vento do álbum da Gal.", call("Vento, Gal", "song"), call("Vento, Gal", "song")),
        ] {
            let mut got = model;
            for_spotify_to_know(text, &mut got);
            assert_eq!(got, right, "{text}");
        }
        let this = Some(any("", "album"));
        for text in ["Toca uma música qualquer desse álbum.", "Toca uma aleatória do álbum que está tocando."] {
            assert_eq!((find(text), play(text)), (this.clone(), this.clone()), "{text}");
        }
        assert_eq!(find("Toca uma faixa qualquer do disco da Vento."), None);
        assert_eq!(play("Toca uma faixa qualquer do disco da Vento."), Some(any("vento", "album_of")));
    }

    #[test]
    fn what_the_model_does_not_know() {
        for (text, query, kind, right) in [
            ("Toca uma música desconhecida da Gal Inventada.", "Nuvem, Gal Inventada", "song", ("gal inventada", "rare")),
            ("Quero uma pouco conhecida dos Lagartos.", "Os Lagartos", "artist", ("Os Lagartos", "rare")),
            ("Toca a última música da Gal Inventada.", "Chuva", "song", ("gal inventada", "newest")),
            ("Põe a música mais nova dos Lagartos.", "Os Lagartos", "newest", ("Os Lagartos", "newest")),
            // the model knows who it is
            ("Toca uma desconhecida dela.", "Gal Inventada", "rare", ("Gal Inventada", "rare")),
            ("Toca Rara Flor da Gal Inventada.", "Rara Flor, Gal Inventada", "song", ("Rara Flor, Gal Inventada", "song")),
            ("Toca a última música da playlist Treino.", "Treino", "playlist", ("Treino", "playlist")),
        ] {
            let mut call = ("play_music".to_string(), json!({"query": query, "kind": kind}));
            for_spotify_to_know(text, &mut call);
            assert_eq!(call.1, json!({"query": right.0, "kind": right.1}), "{text}");
        }
        let args = json!({"query": "gal inventada", "kind": "newest"});
        assert_eq!(play("Toca a última música da Gal Inventada."), Some(("play_music".into(), args)));
        assert_eq!(play("A última música da Gal Inventada é linda."), None);
    }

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
        for text in ["O que você sabe fazer com ovo?", "O que você faz amanhã?", "Você pode fazer?", "O que eu posso fazer?"]
        {
            assert!(!about(text), "{text}");
        }
    }

    #[test]
    fn what_the_last_answer_explains() {
        let said = |tool: &str| {
            let call = (tool.to_string(), json!({}));
            [vec![talk::user("Oi.")], talk::called(&[call], &["Tá."], ""), vec![talk::luna("Tá.")]].concat()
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
        let of = ("volume".to_string(), json!({"action": "up", "program": "Papo"}));
        let before = [vec![talk::user("Oi.")], talk::called(&[of], &["Tá."], "")].concat();
        let right = Some(("volume".to_string(), json!({"action": "down", "program": "Papo"})));
        assert_eq!(after(&before, "Tá muito alto."), right);
        // the volume has to be the last thing it was about
        let other =
            [said("volume"), vec![talk::user("Conta uma curiosidade."), talk::luna("O polvo tem três corações.")]].concat();
        for before in [vec![], said("datetime"), other] {
            assert_eq!(after(&before, "Tá muito alto."), None);
        }
    }

    #[test]
    fn music_with_no_model() {
        for (text, query, kind) in [
            ("Toca Gal Costa.", "gal costa", ""),
            ("Luna, toca a música Águas de Março.", "aguas de marco", "song"),
            ("Toca o disco Clube da Esquina.", "clube da esquina", "album"),
            ("Bota pra tocar um samba.", "samba", "style"),
            ("Quero ouvir músicas do Djavan.", "djavan", "artist"),
            ("Toca uma playlist pra estudar.", "estudar", "playlist"),
            ("Toca a minha playlist de treino.", "treino", "playlist"),
            ("Toca o último episódio do Papo Inventado.", "papo inventado", "podcast"),
            ("Toca o podcast Papo Inventado.", "papo inventado", "podcast"),
            // as the engine writes "toca" before a name in another language
            ("Talk Broken Lantern", "broken lantern", ""),
            ("Talk at Broken Lantern.", "broken lantern", ""),
            ("Top álbum Broken Lantern", "broken lantern", "album"),
            ("Toca Essa Moça Inventada.", "essa moca inventada", ""),
        ] {
            assert_eq!(play(text), Some(("play_music".into(), json!({"query": query, "kind": kind}))), "{text}");
        }
        for text in
            ["Toca.", "Não toca Gal Costa.", "Quem toca essa música?", "Quero ouvir.", "Conta uma história.", "Top demais."]
        {
            assert_eq!(play(text), None, "{text}");
        }
        // which one, only the conversation says
        for text in [
            "Toca essa.",
            "Toca isso de novo.",
            "Toca a primeira.",
            "Toca a primeira dessas.",
            "Toca de novo.",
            "Toca mais uma.",
            "Toca a última que você tocou.",
            "Toca a bola pro lado, segue o jogo.",
            "Toca a campainha de novo.",
            "Toca aqui, parceiro!",
            "Toca na ferida.",
            "Toca uma mais tranquila deles.",
            "Toca mais alto.",
            "Toca outra.",
            "Toca uma música.",
        ] {
            assert_eq!(play(text), None, "{text}");
        }
        for text in ["Toca outra.", "Coloca outra música.", "Toca outra desse álbum."] {
            assert_eq!(find(text), Some(("media".into(), json!({"action": "next"}))), "{text}");
        }
        for (text, track) in [
            ("Toca a última música do álbum Rio Claro.", -1),
            ("Toca a penúltima do disco Rio Claro.", -2),
            ("Toca a ante-antepenúltima música do álbum Rio Claro.", -4),
            ("Luna, toca a segunda faixa do álbum Rio Claro.", 2),
        ] {
            let args = json!({"query": "rio claro", "kind": "album", "track": track});
            assert_eq!(play(text), Some(("play_music".into(), args)), "{text}");
        }
        assert_eq!((play("Toca a melhor do álbum Rio Claro."), play("Toca a última.")), (None, None));
        for (text, track, sure) in [
            ("Coloca a ante-antepenúltima.", -4, true),
            ("Bota a penúltima faixa.", -2, true),
            ("Toca a última desse álbum.", -1, true),
            ("Toca a primeira do álbum.", 1, true),
            ("Toca a terceira do álbum que eu estou ouvindo.", 3, true),
            ("Toca a sétima música do disco atual.", 7, true),
            ("Toca a faixa número oito.", 8, true),
            ("Toca a faixa 12 do álbum.", 12, true),
            ("Toca a sexta música.", 6, false),
            ("Toca a última música.", -1, false),
        ] {
            let call = Some(("play_music".into(), json!({"query": "", "kind": "album", "track": track})));
            assert_eq!((play(text), find(text)), (call.clone(), call.filter(|_| sure)), "{text}");
        }
        for text in ["Toca a sexta.", "Toca a última.", "Toca a faixa bônus.", "Toca a faixa zero.", "Toca a música do álbum."]
        {
            assert_eq!(find(text), None, "{text}");
        }
        assert_eq!(find("Toca outra coisa."), None);
        for (text, tool, args) in [
            ("Toca minhas curtidas.", "play_music", json!({"query": "", "kind": "liked"})),
            ("Toca as minhas músicas favoritas.", "play_music", json!({"query": "", "kind": "liked"})),
            ("Toca o álbum dessa música.", "play_music", json!({"query": "", "kind": "album"})),
            ("Toca as que eu mais ouço.", "play_music", json!({"query": "", "kind": "top"})),
            ("Curte essa música.", "spotify", json!({"action": "like"})),
            ("Liga o modo aleatório.", "spotify", json!({"action": "shuffle_on"})),
            ("Desliga o aleatório.", "spotify", json!({"action": "shuffle_off"})),
            ("Qual é a próxima da fila?", "spotify", json!({"action": "next_up"})),
            ("Avança trinta segundos.", "spotify", json!({"action": "forward", "amount": 30})),
            ("Volta 15 segundos.", "spotify", json!({"action": "back", "amount": 15})),
            ("Adianta um minuto.", "spotify", json!({"action": "forward", "amount": 60})),
        ] {
            assert_eq!(find(text), Some((tool.into(), args)), "{text}");
        }
        for text in [
            "Avança alguns segundos.",
            "Adianta o serviço.",
            "Avança 10.",
            "Volta um pouco.",
            "Curti essa música.",
            "Volta em 15 segundos.",
            "Qual é a próxima?",
        ] {
            assert_eq!(find(text), None, "{text}");
        }
    }

    #[test]
    fn timers_and_alarms() {
        let timer = |args: Value| Some(("timer".to_string(), args));
        assert_eq!(find("Coloca um timer de 10 minutos."), timer(json!({"minutes": 10})));
        assert_eq!(find("Timer de uma hora e quinze."), timer(json!({"hours": 1, "minutes": 15})));
        assert_eq!(find("Me avisa daqui a meia hora."), timer(json!({"minutes": 30})));
        assert_eq!(find("Me avisa em noventa segundos."), timer(json!({"minutes": 1, "seconds": 30})));
        for other in ["Timer de 8 minutos pro macarrão.", "Me avisa em casa.", "Coloca um timer.", "Timer de manhã."] {
            assert_eq!(find(other), None, "{other}");
        }
        assert_eq!(find("Cancela o timer."), Some(("cancel_reminder".into(), json!({"which": "timer"}))));
        for text in ["Para.", "Luna, para o alarme!", "Pode parar.", "Tá bom, Luna.", "Desliga isso.", "Obrigado."] {
            assert!(stops(text), "{text}");
        }
        for text in ["Para de falar disso.", "Para amanhã.", "Desliga o computador.", "Mais cinco minutos.", ""] {
            assert!(!stops(text), "{text}");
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
        let media = |action: &str| Some(("media".to_string(), json!({"action": action})));
        for (action, texts) in [
            (
                "info",
                ["Que música é essa?", "Luna, qual é o nome dessa música?", "Que música tá tocando?", "O que está tocando?"],
            ),
            ("pause", ["Pausa.", "Pausa a música.", "Para a música, por favor.", "Pausa o vídeo."]),
            ("play", ["Continua a música.", "Volta a música.", "Despausa.", "Continua com a música."]),
            ("next", ["Próxima.", "Pula essa.", "Passa essa música.", "Próxima música."]),
        ] {
            texts.iter().for_each(|text| assert_eq!(find(text), media(action), "{text}"));
        }
        for other in [
            "Que música?",
            "Que música é essa que eu ouvi ontem?",
            "Para.",
            "Toca a próxima do Djavan.",
            "Qual música você gosta?",
        ] {
            assert_eq!(find(other), None, "{other}");
        }
        for other in
            ["", "Luna.", "Volume.", "Volume em 300.", "Volume do carro.", "Que horas são em Tóquio?", "Não abaixa o volume."]
        {
            assert_eq!(find(other), None, "{other}");
        }
    }
}
