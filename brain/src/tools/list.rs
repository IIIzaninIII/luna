//! What the model is told about the tools: the same as in `brain_bench/luna.py`, which compared the models with it, and
//! more about the days and the timers. What is about one tool goes here: a line about days in the instructions spoiled
//! the timers.

use serde_json::{Map, Value, json};

use super::memory::{ANOTHER, KINDS, SUBJECTS};

/// The only values that it takes, if there are any.
fn text(description: &str, values: &[&str]) -> Value {
    let mut out = json!({"type": "string", "description": description});
    if !values.is_empty() {
        out["enum"] = json!(values);
    }
    out
}

fn whole(description: &str) -> Value {
    json!({"type": "integer", "description": description, "minimum": 0})
}

fn tool(name: &str, description: &str, required: &[&str], properties: &[(&str, Value)]) -> Value {
    let properties: Map<String, Value> = properties.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
    let parameters = json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false});
    json!({"type": "function", "function": {"name": name, "description": description, "parameters": parameters}})
}

/// Those of the memory, when it is on.
fn memory() -> [Value; 3] {
    let kinds: Vec<&str> = KINDS.iter().map(|k| if k.0 == "others" { ANOTHER } else { k.0 }).chain(["none"]).collect();
    [
        tool(
            "remember",
            "Guarda na memória, para sempre, o que o usuário conta e pede para lembrar ou guardar: \"lembra que...\", \"guarda \
             isso\". Não avisa de nada: \"me lembra de...\" é reminder. Só ela sabe o que pode ser guardado: chame sempre.",
            &["fact", "subject", "kind"],
            &[
                ("fact", text("O fato, em uma frase curta, nas palavras do usuário: \"Minha irmã se chama Lia\"", &[])),
                ("subject", text("O assunto: user é o próprio usuário", &SUBJECTS.map(|s| s.0))),
                ("kind", text("O tipo de dado: another_person é sobre outra pessoa, e none é nenhum destes: gostos, rotina, trabalho", &kinds)),
                ("replaces", text("Se corrige algo que está na memória, o fato antigo, igual ao que está lá", &[])),
            ],
        ),
        tool("forget", "Apaga algo da memória. \"Esquece\", sozinho, é só desistir do pedido.", &["which"], &[
            ("which", text("O fato, ou do que ele fala; last: o último que foi guardado; all: tudo", &[])),
        ]),
        tool("recall", "Lê na memória um assunto que [memória] diz que existe.", &["about"], &[
            ("about", text("O assunto, ou uma palavra dele", &[])),
        ]),
    ]
}

/// `apps`: the programs that can be opened. With none, it takes any name.
pub fn all(apps: &[&str], memory: bool) -> Value {
    let mut all = json!([
        tool(
            "datetime",
            "Diz a hora, a data ou o dia da semana. De outro dia ou de um feriado, diz quando é, o dia da semana e quantos dias \
             faltam ou faz. Você não sabe nada disso: use sempre.",
            &["what"],
            &[
                ("what", text("O que dizer", &["time", "date", "weekday"])),
                ("date", text("Outro dia que não hoje, ou feriado, como foi dito: \"25 de dezembro\", \"Páscoa\"", &[])),
            ],
        ),
        tool("volume", "Muda o volume do computador ou de um programa.", &["action"], &[
            ("action", text(
                "set: vai para a porcentagem, como em \"diminui para 20%\"; up e down: sobe e desce, como em \"diminui em 20%\"; \
                 mute e unmute: tira e volta o som",
                &["set", "up", "down", "mute", "unmute"],
            )),
            ("percent", whole("De 0 a 100. Em set, o volume final; em up e down, quanto mudar. Se não disseram quanto, \
                chame sem ele, e não pergunte: muda um pouco")),
            ("program", text("O programa ou o jogo, só se falaram de um. Vazio é o volume geral", &[])),
        ]),
        tool("open_app", "Abre um programa instalado.", &["name"], &[("name", text("O programa", apps))]),
        tool("close_app", "Fecha um programa. O usuário confirma antes, em outra pergunta que não é sua.", &["name"], &[
            // not the list again: it is long, and what matters is what is open
            ("name", text("O programa, com o nome que ele tem em open_app, ou \"todos\"", &[])),
        ]),
        tool("media", "Controla o que já está tocando.", &["action"], &[
            ("action", text("play: continua; info: diz que música é", &["play", "pause", "next", "previous", "info"])),
        ]),
        tool(
            "play_music",
            "Procura e toca uma música, artista, álbum, estilo ou playlist. Só a busca sabe o que existe: se você não conhece o \
             nome, ou se a transcrição dele é incerta, chame mesmo assim, sem perguntar e sem dizer que não achou. \"Talk\" e \
             \"Top\" no começo da fala costumam ser \"Toca\".",
            &["query", "kind"],
            &[
                ("query", text(
                    "O que procurar, com o nome escrito certo, ou como foi dito se você não o conhece. Se pediram um clima de um \
                     artista, como \"uma calma dele\", escolha você uma música dele que seja assim, e escreva o nome e o artista",
                    &[],
                )),
                ("kind", text(
                    "O que é: style é um gênero, e query é só o nome dele: para um clima, como \"algo calmo\", escolha um gênero \
                     que combine; playlist só se disseram \"playlist\"; podcast toca o último episódio; rare é uma música pouco conhecida de um \
                     artista, e newest a mais nova dele, só com o nome do artista em query; album_of é o álbum em que está a \
                     música que está em query. Com query vazia: liked são as que o \
                     usuário curtiu, top as que ele mais ouve, any uma \
                     aleatória, de ninguém em especial, e for_me uma que ele vá gostar",
                    &["song", "artist", "album", "album_of", "playlist", "style", "podcast", "rare", "newest", "liked", "top", "any", "for_me"],
                )),
                ("random", json!({"type": "boolean", "description": "true se pediram uma música qualquer de um álbum, ou liked e top fora de ordem"})),
                ("track", json!({"type": "integer", "description": "Só para um álbum: o número da faixa, se foi pedida. \"A primeira\" é \
                    1, \"a última\" é -1, \"a penúltima\" é -2 e \"a quarta do fim\" é -4: não conte de memória quantas ele tem. Se não \
                    disseram qual é o álbum, chame com query vazia: vale o que está tocando, ou o último"})),
            ],
        ),
        tool("spotify", "O que mais dá para fazer com a música no Spotify, além de tocar, pausar e pular.", &["action"], &[
            ("action", text(
                "queue: põe uma música na fila; queue_album: põe um álbum inteiro; queue_artist: põe \
                 várias músicas sorteadas de um artista; queue_style: põe uma ou várias de um gênero, com ele em query; queue_liked: põe uma ou várias das curtidas; queue_any: põe uma qualquer, \
                 de ninguém em especial; queue_for_me: põe uma que o usuário vá gostar, pelo que ele ouve; clear_queue: tira da fila; next_up: diz a próxima; shuffle: ordem aleatória; repeat: repete a música ou tudo; forward, \
                 back e restart: avança, volta uns segundos ou recomeça; volume: só se falaram do volume do Spotify; move: passa \
                 para outro aparelho; like e unlike: curte e descurte; add_to_playlist e create_playlist: playlists do usuário",
                &[
                    "queue", "queue_album", "queue_artist", "queue_style", "queue_liked", "queue_any", "queue_for_me", "clear_queue", "next_up", "shuffle_on", "shuffle_off", "repeat_song", "repeat_all", "repeat_off", "forward", "back",
                    "restart", "volume", "volume_up", "volume_down", "move", "like", "unlike", "add_to_playlist", "create_playlist",
                ],
            )),
            ("query", text("A música, se não for a que está tocando. Em queue_album, o álbum e o artista. Em queue_artist, o artista. \
                Em move, o aparelho", &[])),
            ("playlist", text("O nome da playlist", &[])),
            ("amount", whole("Segundos, volume de 0 a 100, ou quantas músicas nas outras de queue, se foi dito")),
        ]),
        tool("timer", "Avisa depois de um tempo contado a partir de agora. Só o tempo basta: não pergunte para que é.", &[], &[
            ("hours", whole("Horas")),
            ("minutes", whole("Minutos")),
            ("seconds", whole("Segundos")),
            ("label", text("Para que é, se foi dito", &[])),
        ]),
        tool("reminder", "Avisa em uma hora marcada.", &["text", "time"], &[
            ("text", text("Do que lembrar", &[])),
            ("time", text("Hora, em 24 horas: HH:MM", &[])),
            ("day", text("Dia, como foi dito: \"amanhã\", \"terça\", \"dia 3\". Vazio se não foi dito", &[])),
        ]),
        tool("list_reminders", "Diz os lembretes e os timers ativos, e quanto falta.", &[], &[]),
        tool("cancel_reminder", "Cancela um lembrete ou um timer. Para mudar um, cancele e crie outro.", &["which"], &[
            ("which", text("Qual: o assunto, \"timer\", o número na lista ou \"todos\"", &[])),
        ]),
        tool(
            "power",
            "Desliga, reinicia ou suspende o computador. O usuário confirma antes, em outra pergunta que não é sua.",
            &["action"],
            &[
                ("action", text("O que fazer", &["off", "restart", "sleep"])),
                ("in_minutes", whole("Daqui a quantos minutos, se foi dito")),
            ],
        ),
        tool("ignore", "Não faz nada: a fala não era para você.", &[], &[]),
    ]);
    if let (true, Some(list)) = (memory, all.as_array_mut()) {
        list.splice(list.len() - 1..list.len() - 1, self::memory());
    }
    all
}
