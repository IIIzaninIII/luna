"""Textos e plano de geração das falas sintéticas do acionador "ei luna" (só biblioteca padrão).

Cada gerador (gerar_leve.py, gerar_xtts.py) chama `planejar(provedor, vozes, ...)` e recebe a mesma
lista de tarefas toda vez (semente fixa), então pode ser interrompido e retomado.
"""
from __future__ import annotations

import hashlib
import random

WAKE_WORD = "ei luna"

# formas isoladas da palavra de ativação (variações de escrita mudam a entonação do TTS)
POS_ISOLADAS = [
    "ei luna", "Ei Luna", "ei, luna", "Ei, Luna.", "ei luna!", "Ei Luna!", "ei luna?",
    "Ei, Luna?", "ei, luna!", "Ei luna...", "Ei, Luna!", "ei Luna.",
]
# comandos depois da palavra (carrier_suffix) — também usados com as confusáveis
COMANDOS = [
    "que horas são?", "acende a luz da sala.", "toca uma música.", "como está o tempo hoje?",
    "desliga a televisão.", "abre o navegador.", "me lembra de comprar pão.",
    "qual é a previsão para amanhã?", "aumenta o volume.", "pausa.", "tudo bem?",
    "para de tocar.", "liga o ventilador.", "que dia é hoje?",
]
# fala antes da palavra (carrier_prefix)
PREFIXOS = ["Olha,", "Bom dia,", "Então,", "Ah,", "Ô,"]

CONFUSAVEIS = [
    "ei lua", "ei luma", "ei duna", "ei lina", "ei lona", "luna", "ei lula", "e a lua", "a lua",
    "ei lu", "aluna", "luana", "ei luan", "ei uma", "lunar", "ei lúcia", "ei luz", "ei Bruna",
    "ei nunca", "ei juma",
]

# fração das tarefas de cada provedor (o resto da variedade vem das vozes)
PARTES = {"xtts": 0.50, "piper": 0.25, "kokoro": 0.25}
N_POS = 2000  # positivas geradas no total (o filtro por ASR descarta parte)
N_NEG = 110  # por confusável, no total
VELOCIDADE = (0.8, 1.25)


def _cap(s: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in s.split())


def variantes(frase: str) -> list[str]:
    """Formas de escrita de uma frase curta: caixa, vírgula depois do "ei" e pontuação final."""
    bases = {frase, _cap(frase)}
    if frase.lower().startswith("ei "):
        resto = frase[3:]
        bases |= {"ei, " + resto, "Ei, " + _cap(resto)}
    out = []
    for b in sorted(bases):
        out += [b, b + "!", b + "?", b + "."]
    return out


def _isolada_neg(rng: random.Random, frase: str) -> str:
    return rng.choice(variantes(frase))


def tarefas_base(seed: int = 7, n_pos: int = N_POS, n_neg: int = N_NEG) -> list[dict]:
    """Todas as tarefas (sem provedor), em ordem fixa."""
    rng = random.Random(seed)
    out: list[dict] = []
    for i in range(n_pos):
        r = rng.random()
        if r < 0.55:
            txt, forma = rng.choice(POS_ISOLADAS), "isolated"
        elif r < 0.90:
            w = rng.choice(["ei luna,", "Ei Luna,", "Ei, Luna,", "ei, luna,"])
            txt, forma = f"{w} {rng.choice(COMANDOS)}", "carrier_suffix"
        else:
            w = rng.choice(["ei luna!", "ei Luna.", "ei luna?", "ei, Luna!"])
            txt, forma = f"{rng.choice(PREFIXOS)} {w}", "carrier_prefix"
        out.append(dict(category="positive", label=1, phrase=WAKE_WORD, text=txt, text_form=forma))
    for conf in CONFUSAVEIS:
        for i in range(n_neg):
            if rng.random() < 0.7:
                txt, forma = _isolada_neg(rng, conf), "isolated"
            else:
                base = rng.choice([conf, _cap(conf)])
                txt, forma = f"{base}, {rng.choice(COMANDOS)}", "carrier_suffix"
            out.append(dict(category="adversarial", label=0, phrase=conf, text=txt, text_form=forma))
    for t in out:
        t["speed"] = round(rng.uniform(*VELOCIDADE), 3)
        t["seed"] = rng.randrange(2**31)
    return out


def planejar(provedor: str, vozes: list[str], seed: int = 7) -> list[dict]:
    """Tarefas deste provedor: uma fatia fixa de `tarefas_base`, repartida entre as vozes."""
    base = tarefas_base(seed)
    rng = random.Random(seed + 1)
    nomes = list(PARTES)
    dono = [rng.choices(nomes, weights=[PARTES[n] for n in nomes])[0] for _ in base]
    minhas = [dict(t) for t, d in zip(base, dono) if d == provedor]
    return _repartir(minhas, provedor, vozes, seed)


def planejar_extra(provedor: str, vozes: list[str], n_pos: int, n_neg: int, seed: int = 101) -> list[dict]:
    """Plano à parte para um provedor acrescentado depois (não mexe nas tarefas dos outros)."""
    return _repartir(tarefas_base(seed, n_pos, n_neg), provedor, vozes, seed)


def _repartir(minhas: list[dict], provedor: str, vozes: list[str], seed: int) -> list[dict]:
    rng2 = random.Random(f"{seed}-{provedor}")
    ordem = list(range(len(minhas)))
    rng2.shuffle(ordem)
    for k, i in enumerate(ordem):  # rodízio sobre ordem embaralhada: cada voz recebe de tudo
        t = minhas[i]
        t["provider"] = provedor
        t["voice_id"] = vozes[k % len(vozes)]
        h = hashlib.sha1(f"{provedor}|{t['voice_id']}|{t['text']}|{t['seed']}".encode()).hexdigest()[:10]
        t["id"] = f"{provedor}-{h}"
    return minhas
