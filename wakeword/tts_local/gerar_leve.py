"""Gera as falas do Kokoro v1.0 (ONNX) e das vozes Piper pt_BR. Rodar com .venv/leve.

Uso: .venv/leve/Scripts/python.exe -X utf8 gerar_leve.py [kokoro|piper ...]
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
from comum import Manifesto, cortar_chiado  # noqa: E402
from textos import planejar  # noqa: E402

HF = os.path.expanduser("~/.cache/huggingface/hub")

# Kokoro: 3 vozes pt-BR + misturas 60/40 com vozes de outras línguas latinas (timbres novos).
# pm_santa fica fora das misturas para poder ir inteira para o teste sem vazar no treino.
KOKORO_VOZES = {
    "pf_dora": [("pf_dora", 1.0)],
    "pm_alex": [("pm_alex", 1.0)],
    "pm_santa": [("pm_santa", 1.0)],
    "pf_dora+if_sara": [("pf_dora", 0.6), ("if_sara", 0.4)],
    "pf_dora+ff_siwis": [("pf_dora", 0.6), ("ff_siwis", 0.4)],
    "pm_alex+em_alex": [("pm_alex", 0.6), ("em_alex", 0.4)],
    "pm_alex+im_nicola": [("pm_alex", 0.6), ("im_nicola", 0.4)],
}
PIPER_VOZES = ["pt_BR-cadu-medium", "pt_BR-edresson-low", "pt_BR-faber-medium", "pt_BR-jeff-medium"]


def kokoro() -> None:
    from kokoro_onnx import Kokoro

    snap = glob.glob(f"{HF}/models--mikkoph--kokoro-onnx/snapshots/*")[0]
    k = Kokoro(f"{snap}/kokoro-v1.0.onnx", f"{snap}/voices-v1.0.bin")
    estilos = {n: sum(w * k.get_voice_style(v) for v, w in mix).astype(np.float32)
               for n, mix in KOKORO_VOZES.items()}
    m = Manifesto("kokoro")
    tarefas = [t for t in planejar("kokoro", list(KOKORO_VOZES)) if t["id"] not in m.feitos]
    print(f"kokoro: {len(tarefas)} a gerar")
    for i, t in enumerate(tarefas):
        a, sr = k.create(t["text"], voice=estilos[t["voice_id"]], speed=t["speed"], lang="pt-br")
        a, cortado = cortar_chiado(a, sr, t["text"])
        m.salvar(t, a, sr, {"model": "kokoro-v1.0-onnx", "tts_input": t["text"], "chiado_cortado_s": cortado,
                            "tts_key": "mix=" + "+".join(f"{v}:{w}" for v, w in KOKORO_VOZES[t["voice_id"]]),
                            "gender": "female" if t["voice_id"].startswith("pf_") else "male"})
        if i % 200 == 0:
            print(f"  kokoro {i}/{len(tarefas)}", flush=True)
    m.fechar()


def piper() -> None:
    from piper import PiperVoice, SynthesisConfig

    caminhos = {os.path.basename(p)[:-5]: p for p in
                glob.glob(f"{HF}/models--rhasspy--piper-voices/snapshots/*/pt/pt_BR/*/*/*.onnx")}
    vozes = {n: PiperVoice.load(caminhos[n]) for n in PIPER_VOZES}
    m = Manifesto("piper")
    tarefas = [t for t in planejar("piper", PIPER_VOZES) if t["id"] not in m.feitos]
    print(f"piper: {len(tarefas)} a gerar")
    for i, t in enumerate(tarefas):
        rng = random.Random(t["seed"])
        cfg = SynthesisConfig(length_scale=1.0 / t["speed"], noise_scale=round(rng.uniform(0.4, 0.8), 3),
                              noise_w_scale=round(rng.uniform(0.3, 0.9), 3))
        v = vozes[t["voice_id"]]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            v.synthesize_wav(t["text"], w, syn_config=cfg)
        buf.seek(0)
        with wave.open(buf, "rb") as w:
            sr = w.getframerate()
            a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        m.salvar(t, a, sr, {"model": t["voice_id"], "tts_input": t["text"],
                            "tts_key": f"noise_scale={cfg.noise_scale};noise_w={cfg.noise_w_scale}"})
        if i % 200 == 0:
            print(f"  piper {i}/{len(tarefas)}", flush=True)
    m.fechar()


if __name__ == "__main__":
    for nome in sys.argv[1:] or ["kokoro", "piper"]:
        {"kokoro": kokoro, "piper": piper}[nome]()
