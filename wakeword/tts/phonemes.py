"""Phonemes (espeak-ng pt-br, through Piper) and the edit distance of every confusable to "ei luna".
Writes output_wav/phonemes.json, read by build_parquet.py (adversarial_distance column). Run with .venv/light.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from piper import PiperVoice  # noqa: E402
from texts import CONFUSABLES, WAKE_WORD  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
p = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--rhasspy--piper-voices/snapshots/*/pt/pt_BR/faber/medium/*.onnx"))[0]
v = PiperVoice.load(p)


def phon(s):
    return [c for sent in v.phonemize(s) for c in sent if c not in "ˈˌ"]


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


w = phon(WAKE_WORD)
out = {"wake_word": {"text": WAKE_WORD, "ipa": "".join(w)}, "confusables": {}}
for c in CONFUSABLES:
    f = phon(c)
    out["confusables"][c] = {"ipa": "".join(f),
                             "distance": lev([x for x in f if x != " "], [x for x in w if x != " "])}
os.makedirs(os.path.join(HERE, "output_wav"), exist_ok=True)
with open(os.path.join(HERE, "output_wav", "phonemes.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
