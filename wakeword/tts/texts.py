"""Texts and generation plan for the synthetic "ei luna" speech (standard library only).

Every generator (gen_light.py, gen_xtts.py) calls `plan(provider, voices, ...)` and gets the same
task list every time (fixed seed), so it can be interrupted and resumed.
The phrases are Portuguese on purpose: they are what the TTS voices say.
"""
from __future__ import annotations

import hashlib
import random

WAKE_WORD = "ei luna"

# isolated forms of the wake word (spelling variations change the TTS intonation)
POS_ISOLATED = [
    "ei luna", "Ei Luna", "ei, luna", "Ei, Luna.", "ei luna!", "Ei Luna!", "ei luna?",
    "Ei, Luna?", "ei, luna!", "Ei luna...", "Ei, Luna!", "ei Luna.",
]
# commands after the wake word (carrier_suffix) — also used with the confusables
COMMANDS = [
    "que horas são?", "acende a luz da sala.", "toca uma música.", "como está o tempo hoje?",
    "desliga a televisão.", "abre o navegador.", "me lembra de comprar pão.",
    "qual é a previsão para amanhã?", "aumenta o volume.", "pausa.", "tudo bem?",
    "para de tocar.", "liga o ventilador.", "que dia é hoje?",
]
# speech before the wake word (carrier_prefix)
PREFIXES = ["Olha,", "Bom dia,", "Então,", "Ah,", "Ô,"]

CONFUSABLES = [
    "ei lua", "ei luma", "ei duna", "ei lina", "ei lona", "luna", "ei lula", "e a lua", "a lua",
    "ei lu", "aluna", "luana", "ei luan", "ei uma", "lunar", "ei lúcia", "ei luz", "ei Bruna",
    "ei nunca", "ei juma",
]

# share of the tasks for each provider (the rest of the variety comes from the voices)
SHARES = {"xtts": 0.50, "piper": 0.25, "kokoro": 0.25}
N_POS = 2000  # positives generated in total (the ASR filter drops part of them)
N_NEG = 110  # per confusable, in total
SPEED = (0.8, 1.25)


def _cap(s: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in s.split())


def variants(phrase: str) -> list[str]:
    """Spellings of a short phrase: case, a comma after "ei" and final punctuation."""
    bases = {phrase, _cap(phrase)}
    if phrase.lower().startswith("ei "):
        rest = phrase[3:]
        bases |= {"ei, " + rest, "Ei, " + _cap(rest)}
    out = []
    for b in sorted(bases):
        out += [b, b + "!", b + "?", b + "."]
    return out


def _isolated_neg(rng: random.Random, phrase: str) -> str:
    return rng.choice(variants(phrase))


def base_tasks(seed: int = 7, n_pos: int = N_POS, n_neg: int = N_NEG) -> list[dict]:
    """Every task (with no provider), in a fixed order."""
    rng = random.Random(seed)
    out: list[dict] = []
    for i in range(n_pos):
        r = rng.random()
        if r < 0.55:
            txt, form = rng.choice(POS_ISOLATED), "isolated"
        elif r < 0.90:
            w = rng.choice(["ei luna,", "Ei Luna,", "Ei, Luna,", "ei, luna,"])
            txt, form = f"{w} {rng.choice(COMMANDS)}", "carrier_suffix"
        else:
            w = rng.choice(["ei luna!", "ei Luna.", "ei luna?", "ei, Luna!"])
            txt, form = f"{rng.choice(PREFIXES)} {w}", "carrier_prefix"
        out.append(dict(category="positive", label=1, phrase=WAKE_WORD, text=txt, text_form=form))
    for conf in CONFUSABLES:
        for i in range(n_neg):
            if rng.random() < 0.7:
                txt, form = _isolated_neg(rng, conf), "isolated"
            else:
                base = rng.choice([conf, _cap(conf)])
                txt, form = f"{base}, {rng.choice(COMMANDS)}", "carrier_suffix"
            out.append(dict(category="adversarial", label=0, phrase=conf, text=txt, text_form=form))
    for t in out:
        t["speed"] = round(rng.uniform(*SPEED), 3)
        t["seed"] = rng.randrange(2**31)
    return out


def plan(provider: str, voices: list[str], seed: int = 7) -> list[dict]:
    """This provider's tasks: a fixed slice of `base_tasks`, split among the voices."""
    base = base_tasks(seed)
    rng = random.Random(seed + 1)
    names = list(SHARES)
    owner = [rng.choices(names, weights=[SHARES[n] for n in names])[0] for _ in base]
    mine = [dict(t) for t, d in zip(base, owner) if d == provider]
    return _split(mine, provider, voices, seed)


def plan_extra(provider: str, voices: list[str], n_pos: int, n_neg: int, seed: int = 101) -> list[dict]:
    """A separate plan for a provider added later (does not touch the other providers' tasks)."""
    return _split(base_tasks(seed, n_pos, n_neg), provider, voices, seed)


def _split(mine: list[dict], provider: str, voices: list[str], seed: int) -> list[dict]:
    rng2 = random.Random(f"{seed}-{provider}")
    order = list(range(len(mine)))
    rng2.shuffle(order)
    for k, i in enumerate(order):  # round-robin over a shuffled order: every voice gets a bit of everything
        t = mine[i]
        t["provider"] = provider
        t["voice_id"] = voices[k % len(voices)]
        h = hashlib.sha1(f"{provider}|{t['voice_id']}|{t['text']}|{t['seed']}".encode()).hexdigest()[:10]
        t["id"] = f"{provider}-{h}"
    return mine
