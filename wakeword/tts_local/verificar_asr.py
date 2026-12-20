"""Transcreve cada WAV gerado com Whisper large-v3-turbo (faster-whisper, GPU) para controle de qualidade.
O ASR não entra no treino: serve para descartar falas estragadas e localizar o fim de "luna" nas frases.
Rodar com .venv/xtts (usa as DLLs CUDA do PyTorch). Retomável: pula ids já em saida_wav/asr.jsonl.

Uso: .venv/xtts/Scripts/python.exe -X utf8 verificar_asr.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import torch

os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), "lib"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import AQUI, WAVS  # noqa: E402

MODELO = "deepdml/faster-whisper-large-v3-turbo-ct2"


def main() -> None:
    snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{MODELO.replace('/', '--')}/snapshots/*"))[0]
    m = WhisperModel(snap, device="cuda", compute_type="float16")
    saida = WAVS / "asr.jsonl"
    feitos = set()
    if saida.exists():
        feitos = {json.loads(l)["id"] for l in saida.read_text(encoding="utf-8").splitlines() if l.strip()}
    regs = []
    for arq in sorted(WAVS.glob("*.jsonl")):
        if arq.stem in ("asr", "tempos"):
            continue
        regs += [json.loads(l) for l in arq.read_text(encoding="utf-8").splitlines() if l.strip()]
    regs = [r for r in regs if r["id"] not in feitos]
    print(f"asr: {len(regs)} a transcrever")
    t0 = time.perf_counter()
    with saida.open("a", encoding="utf-8") as f:
        for i, r in enumerate(regs):
            a, sr = sf.read(AQUI / r["wav"], dtype="float32")
            segs, _ = m.transcribe(np.asarray(a, np.float32), language="pt", beam_size=5, word_timestamps=True,
                                   condition_on_previous_text=False, vad_filter=False)
            segs = list(segs)
            words = [[w.word.strip(), round(w.start, 3), round(w.end, 3), round(w.probability, 3)]
                     for s in segs for w in (s.words or [])]
            f.write(json.dumps({"id": r["id"], "texto": "".join(s.text for s in segs).strip(), "palavras": words,
                                "no_speech": round(max((s.no_speech_prob for s in segs), default=1.0), 3)},
                               ensure_ascii=False) + "\n")
            if i % 500 == 0:
                print(f"  asr {i}/{len(regs)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    print(f"asr: {len(regs)} em {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
