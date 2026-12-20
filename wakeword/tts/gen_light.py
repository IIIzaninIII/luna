"""Generates the Kokoro v1.0 (ONNX) and Piper pt_BR speech. Run with .venv/light.

Usage: .venv/light/Scripts/python.exe -X utf8 gen_light.py [kokoro|piper ...]
"""
from __future__ import annotations

import glob
import os
import random
import sys
import wave
import io

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Manifest, cut_hiss  # noqa: E402
from texts import plan  # noqa: E402

HF = os.path.expanduser("~/.cache/huggingface/hub")

# Kokoro: 3 pt-BR voices + 60/40 mixes with voices of other Romance languages (new timbres).
# pm_santa stays out of the mixes so it can go entirely to the test set without leaking into training.
KOKORO_VOICES = {
    "pf_dora": [("pf_dora", 1.0)],
    "pm_alex": [("pm_alex", 1.0)],
    "pm_santa": [("pm_santa", 1.0)],
    "pf_dora+if_sara": [("pf_dora", 0.6), ("if_sara", 0.4)],
    "pf_dora+ff_siwis": [("pf_dora", 0.6), ("ff_siwis", 0.4)],
    "pm_alex+em_alex": [("pm_alex", 0.6), ("em_alex", 0.4)],
    "pm_alex+im_nicola": [("pm_alex", 0.6), ("im_nicola", 0.4)],
}
PIPER_VOICES = ["pt_BR-cadu-medium", "pt_BR-edresson-low", "pt_BR-faber-medium", "pt_BR-jeff-medium"]


def kokoro() -> None:
    from kokoro_onnx import Kokoro

    snap = glob.glob(f"{HF}/models--mikkoph--kokoro-onnx/snapshots/*")[0]
    k = Kokoro(f"{snap}/kokoro-v1.0.onnx", f"{snap}/voices-v1.0.bin")
    styles = {n: sum(w * k.get_voice_style(v) for v, w in mix).astype(np.float32)
              for n, mix in KOKORO_VOICES.items()}
    m = Manifest("kokoro")
    tasks = [t for t in plan("kokoro", list(KOKORO_VOICES)) if t["id"] not in m.done]
    print(f"kokoro: {len(tasks)} to generate")
    for i, t in enumerate(tasks):
        a, sr = k.create(t["text"], voice=styles[t["voice_id"]], speed=t["speed"], lang="pt-br")
        a, cut = cut_hiss(a, sr, t["text"])
        m.save(t, a, sr, {"model": "kokoro-v1.0-onnx", "tts_input": t["text"], "hiss_cut_s": cut,
                          "tts_key": "mix=" + "+".join(f"{v}:{w}" for v, w in KOKORO_VOICES[t["voice_id"]]),
                          "gender": "female" if t["voice_id"].startswith("pf_") else "male"})
        if i % 200 == 0:
            print(f"  kokoro {i}/{len(tasks)}", flush=True)
    m.close()


def piper() -> None:
    from piper import PiperVoice, SynthesisConfig

    paths = {os.path.basename(p)[:-5]: p for p in
             glob.glob(f"{HF}/models--rhasspy--piper-voices/snapshots/*/pt/pt_BR/*/*/*.onnx")}
    voices = {n: PiperVoice.load(paths[n]) for n in PIPER_VOICES}
    m = Manifest("piper")
    tasks = [t for t in plan("piper", PIPER_VOICES) if t["id"] not in m.done]
    print(f"piper: {len(tasks)} to generate")
    for i, t in enumerate(tasks):
        rng = random.Random(t["seed"])
        cfg = SynthesisConfig(length_scale=1.0 / t["speed"], noise_scale=round(rng.uniform(0.4, 0.8), 3),
                              noise_w_scale=round(rng.uniform(0.3, 0.9), 3))
        v = voices[t["voice_id"]]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            v.synthesize_wav(t["text"], w, syn_config=cfg)
        buf.seek(0)
        with wave.open(buf, "rb") as w:
            sr = w.getframerate()
            a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        m.save(t, a, sr, {"model": t["voice_id"], "tts_input": t["text"],
                          "tts_key": f"noise_scale={cfg.noise_scale};noise_w={cfg.noise_w_scale}"})
        if i % 200 == 0:
            print(f"  piper {i}/{len(tasks)}", flush=True)
    m.close()


if __name__ == "__main__":
    for name in sys.argv[1:] or ["kokoro", "piper"]:
        {"kokoro": kokoro, "piper": piper}[name]()
