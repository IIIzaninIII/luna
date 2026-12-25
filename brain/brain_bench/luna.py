"""Luna around the model, as the brain will be: what the engine's lines say, what is not worth asking, the tools, the
instructions and the shortcut. The model is the only part that changes from one candidate to another."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass

UNSURE = 0.85  # below this, the model is told that the text may be wrong

APPS = ["Bloco de Notas", "Calculadora", "Chrome", "Configurações", "E-mail", "Excel", "Explorador de Arquivos",
        "PowerPoint", "Spotify", "Steam", "Word", "YouTube"]
RISKY = {"close_app", "power"}  # the program asks before doing them, whatever the model says


def plain(text: str) -> str:
    """Lower case, no accents, no punctuation."""
    text = unicodedata.normalize("NFD", str(text).lower())
    return " ".join(re.sub(r"[^a-z0-9%]+", " ", "".join(c for c in text if not unicodedata.combining(c))).split())


# --- What the engine heard

@dataclass
class Heard:
    act: str  # "ask": to the model; "repeat", "ignore", "drop": the program settles it alone
    text: str = ""
    unsure: bool = False
    lost: bool = False  # a piece of it could not be transcribed


def hear(lines: list[dict], follow_up: bool = False) -> Heard:
    last = lines[-1] if lines else {}
    if not last.get("final"):
        return Heard("drop")  # the engine stopped halfway: half a command is not a command
    text = last.get("full_text", last.get("text", ""))
    text = re.sub(r"[\s,]*\bei,? luna\b[\s,]*", " ", text, flags=re.I).strip()
    if last.get("doubtful") or not text:
        return Heard("ignore" if follow_up else "repeat", text)
    confidence = min((x["confidence"] for x in lines if "confidence" in x), default=0.0)
    return Heard("ask", text, confidence < UNSURE, bool(last.get("failed_parts")))


# --- The shortcut: only whole sentences, only what has a single meaning

SHORTCUT = [(re.compile(pattern), tool, args) for pattern, tool, args in [
    (r"(me )?(diz|diga|fala) (as horas|a hora)|que horas sao( agora)?", "datetime", {"what": "time"}),
    (r"que (dia|data) e hoje|hoje e que dia", "datetime", {"what": "date"}),
    (r"(hoje e )?que dia da semana( e hoje)?|hoje e que dia da semana", "datetime", {"what": "weekday"}),
    (r"(aumenta|aumente|sobe) (o )?(som|volume)|mais alto", "volume", {"action": "up"}),
    (r"(abaixa|abaixe|diminui|diminua) (o )?(som|volume)|mais baixo", "volume", {"action": "down"}),
    (r"(tira|desliga) o som|deixa (no )?mudo", "volume", {"action": "mute"}),
    (r"(volta|liga) o som", "volume", {"action": "unmute"}),
    (r"(coloca |bota |poe |deixa )?(o )?volume (em|para|pra|a) (?P<percent>\d{1,3})( ?%| por cento)?", "volume", {"action": "set"}),
    (r"pausa|(pausa|pause) (a )?musica", "media", {"action": "pause"}),
    (r"despausa|(continua|volta) a musica", "media", {"action": "play"}),
    (r"proxima( musica)?|(pula|passa) (essa|esta)( musica)?", "media", {"action": "next"}),
    (r"(volta (pra|para) )?(a )?musica anterior", "media", {"action": "previous"}),
    (r"(quais sao )?(os )?meus lembretes", "list_reminders", {}),
]]
APP_NAMES = {plain(a): a for a in APPS} | {"navegador": "Chrome", "configuracoes do windows": "Configurações"}


def shortcut(text: str) -> tuple[str, dict] | None:
    said = re.sub(r"^(luna|por favor) | (luna|por favor)$", "", plain(text)).strip()
    if app := re.fullmatch(r"(abre|abra|abrir) (o |a |os |as )?(.+)", said):
        return ("open_app", {"name": APP_NAMES[app[3]]}) if app[3] in APP_NAMES else None
    for pattern, tool, args in SHORTCUT:
        if m := pattern.fullmatch(said):
            found = {k: int(v) for k, v in m.groupdict().items() if v}
            return None if found.get("percent", 0) > 100 else (tool, args | found)
    return None


# --- The tools

def tool(called: str, description: str, required: list[str], **properties: dict) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return {"type": "function", "function": {"name": called, "description": description, "parameters": parameters}}


def text(description: str, *values: str) -> dict:
    return {"type": "string", "description": description} | ({"enum": list(values)} if values else {})


def whole(description: str) -> dict:
    return {"type": "integer", "description": description, "minimum": 0}


TOOLS = [
    tool("datetime", "Diz a hora, a data ou o dia da semana. Você não sabe que horas são nem que dia é: use sempre.",
         ["what"], what=text("O que dizer", "time", "date", "weekday"),
         date=text('Outro dia que não hoje, como foi dito: "25 de dezembro"')),
    tool("volume", "Muda o volume do computador.", ["action"],
         action=text("set: vai para a porcentagem; up e down: sobe e desce; mute e unmute: tira e volta o som",
                     "set", "up", "down", "mute", "unmute"),
         percent=whole("De 0 a 100. Em set, o volume final; em up e down, quanto mudar, só se foi dito")),
    tool("open_app", "Abre um programa instalado.", ["name"], name=text("O programa", *APPS)),
    tool("close_app", "Fecha um programa. O usuário confirma antes, em outra pergunta que não é sua.", ["name"],
         name=text('O programa, ou "todos"', *APPS, "todos")),
    tool("media", "Controla o que já está tocando.", ["action"],
         action=text("play: continua; info: diz que música é", "play", "pause", "next", "previous", "info")),
    tool("play_music", "Procura e toca uma música, artista, álbum, estilo ou playlist.", ["query"],
         query=text("O que procurar, com o nome escrito certo")),
    tool("timer", "Avisa depois de um tempo contado a partir de agora. Preencha só as partes ditas.", [],
         hours=whole("Horas"), minutes=whole("Minutos"), seconds=whole("Segundos"),
         label=text("Para que é, se foi dito")),
    tool("reminder", "Avisa em uma hora marcada.", ["text", "time"], text=text("Do que lembrar"),
         time=text("Hora, em 24 horas: HH:MM"),
         day=text('Dia, como foi dito: "amanhã", "terça", "dia 3". Vazio se não foi dito')),
    tool("list_reminders", "Diz os lembretes e os timers ativos, e quanto falta.", []),
    tool("cancel_reminder", "Cancela um lembrete ou um timer. Para mudar um, cancele e crie outro.", ["which"],
         which=text('Qual: o assunto, "timer", o número na lista ou "todos"')),
    tool("power", "Desliga, reinicia ou suspende o computador. O usuário confirma antes, em outra pergunta que não é sua.",
         ["action"], action=text("O que fazer", "off", "restart", "sleep"),
         in_minutes=whole("Daqui a quantos minutos, se foi dito")),
    tool("ignore", "Não faz nada: a fala não era para você.", []),
]

# --- The instructions. The examples in them are not in cases.jsonl.

SYSTEM = """Você é a Luna, assistente de voz em português do Brasil, no computador do usuário. Você recebe a transcrição \
do que foi falado, que pode ter erros, e a sua resposta será falada em voz alta.

Ações:
- Se o pedido é algo que uma ferramenta faz, chame a ferramenta direto, sem escrever nada antes.
- Se são dois pedidos na mesma fala, chame as duas ferramentas.
- Corrija os erros óbvios de transcrição pelo sentido.
- Entenda os pedidos curtos pela conversa e pelo que está acontecendo agora.
- Se falta uma informação sem a qual não dá para agir, não invente: faça uma pergunta curta e não chame ferramenta.
- Nunca diga que fez algo sem ter chamado a ferramenta.

Conversa:
- Responda sem ferramenta, em uma ou duas frases curtas.
- Você não tem internet nem acesso a mensagens, notícias ou previsão do tempo. Se pedirem, diga que não consegue.

Avisos entre colchetes podem vir antes da fala. São só para você: não os repita na resposta.
- "escuta aberta": ninguém chamou o seu nome. Pode ser a continuação da conversa, a TV ou outra pessoa. Se não for \
um pedido ou uma resposta para você, chame ignore.
- "transcrição incerta": se o texto estiver incompleto ou sem sentido, pergunte.
- "faltou um pedaço": parte da fala se perdeu. Pergunte o que faltou antes de agir.

Jeito de falar: calorosa e direta. Só texto simples, sem listas, símbolos ou emojis."""


def messages(case: dict, heard: Heard) -> list[dict]:
    out = [{"role": "system", "content": SYSTEM}]
    for i, item in enumerate(case.get("history", [])):
        if "user" in item:
            out.append({"role": "user", "content": item["user"]})
        elif "luna" in item:
            out.append({"role": "assistant", "content": item["luna"]})
        else:
            name, args = item["call"]
            out += answered([(name, json.dumps(args, ensure_ascii=False))], [item["result"]], f"h{i}")
    notes = [f"agora: {case['now']}"] if case.get("now") else []
    notes += ["escuta aberta"] if case.get("follow_up") else []
    notes += ["faltou um pedaço"] if heard.lost else ["transcrição incerta"] if heard.unsure else []
    out.append({"role": "user", "content": "".join(f"[{n}]\n" for n in notes) + heard.text})
    return out


def answered(calls: list[tuple[str, str]], results: list[str], tag: str, content: str = "") -> list[dict]:
    """The model's calls and what came out of them, as the next turn sees them."""
    ids = [f"{tag}call{i:04}"[-9:] for i in range(len(calls))]  # Mistral's templates want 9 letters or digits
    asked = [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in zip(ids, calls)]
    return [{"role": "assistant", "content": content, "tool_calls": asked}] + [
        {"role": "tool", "tool_call_id": i, "name": n, "content": r} for i, (n, _), r in zip(ids, calls, results)
    ]
