//! What the model is told about the tools: the same as in `brain_bench/luna.py`, which compared the models with it, and
//! more about the days and the timers. What is about one tool goes here: a line about days in the instructions spoiled
//! the timers.

use serde_json::{Map, Value, json};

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
    let not_yet = " Ainda não funciona: chame se pedirem, mas nunca diga que sabe fazer isto.";
    let description = description.to_string() + if super::ready(name) { "" } else { not_yet };
    let parameters = json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false});
    json!({"type": "function", "function": {"name": name, "description": description, "parameters": parameters}})
}

/// `apps`: the programs that can be opened. With none, it takes any name.
pub fn all(apps: &[&str]) -> Value {
    let closing: Vec<&str> = if apps.is_empty() { vec![] } else { apps.iter().copied().chain(["todos"]).collect() };
    json!([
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
        tool("volume", "Muda o volume do computador.", &["action"], &[
            ("action", text(
                "set: vai para a porcentagem; up e down: sobe e desce; mute e unmute: tira e volta o som",
                &["set", "up", "down", "mute", "unmute"],
            )),
            ("percent", whole("De 0 a 100. Em set, o volume final; em up e down, quanto mudar, só se foi dito")),
        ]),
        tool("open_app", "Abre um programa instalado.", &["name"], &[("name", text("O programa", apps))]),
        tool("close_app", "Fecha um programa. O usuário confirma antes, em outra pergunta que não é sua.", &["name"], &[
            ("name", text("O programa, ou \"todos\"", &closing)),
        ]),
        tool("media", "Controla o que já está tocando.", &["action"], &[
            ("action", text("play: continua; info: diz que música é", &["play", "pause", "next", "previous", "info"])),
        ]),
        tool("play_music", "Procura e toca uma música, artista, álbum, estilo ou playlist.", &["query"], &[
            ("query", text("O que procurar, com o nome escrito certo", &[])),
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
    ])
}
