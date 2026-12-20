"""Fonemas (espeak-ng pt-br, via Piper) e distância de edição de cada confusável para "ei luna".
Grava saida_wav/fonemas.json, lido pelo montar_parquet.py (coluna adversarial_distance). Rodar com .venv/leve.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from piper import PiperVoice  # noqa: E402
from textos import CONFUSAVEIS, WAKE_WORD  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
p = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--rhasspy--piper-voices/snapshots/*/pt/pt_BR/faber/medium/*.onnx"))[0]
v = PiperVoice.load(p)


def fon(s):
    return [c for sent in v.phonemize(s) for c in sent if c not in "ˈˌ"]


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


w = fon(WAKE_WORD)
out = {"wake_word": {"texto": WAKE_WORD, "ipa": "".join(w)}, "confusaveis": {}}
for c in CONFUSAVEIS:
    f = fon(c)
    out["confusaveis"][c] = {"ipa": "".join(f),
                             "distancia": lev([x for x in f if x != " "], [x for x in w if x != " "])}
os.makedirs(os.path.join(AQUI, "saida_wav"), exist_ok=True)
with open(os.path.join(AQUI, "saida_wav", "fonemas.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
