"""Transcribes every generated WAV with Whisper large-v3-turbo (faster-whisper, GPU) for quality control.
The ASR is not used for training: it drops broken utterances and finds the end of "luna" in sentences.
Run with .venv/xtts (uses PyTorch's CUDA DLLs). Resumable: skips ids already in output_wav/asr.jsonl.

Usage: .venv/xtts/Scripts/python.exe -X utf8 check_asr.py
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
from common import HERE, WAVS  # noqa: E402

MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"


def main() -> None:
    snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{MODEL.replace('/', '--')}/snapshots/*"))[0]
    m = WhisperModel(snap, device="cuda", compute_type="float16")
    out = WAVS / "asr.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    recs = []
    for f in sorted(WAVS.glob("*.jsonl")):
        if f.stem in ("asr", "timings"):
            continue
        recs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r["id"] not in done]
    print(f"asr: {len(recs)} to transcribe")
    t0 = time.perf_counter()
    with out.open("a", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            a, sr = sf.read(HERE / r["wav"], dtype="float32")
            segs, _ = m.transcribe(np.asarray(a, np.float32), language="pt", beam_size=5, word_timestamps=True,
                                   condition_on_previous_text=False, vad_filter=False)
            segs = list(segs)
            words = [[w.word.strip(), round(w.start, 3), round(w.end, 3), round(w.probability, 3)]
                     for s in segs for w in (s.words or [])]
            f.write(json.dumps({"id": r["id"], "text": "".join(s.text for s in segs).strip(), "words": words,
                                "no_speech": round(max((s.no_speech_prob for s in segs), default=1.0), 3)},
                               ensure_ascii=False) + "\n")
            if i % 500 == 0:
                print(f"  asr {i}/{len(recs)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    print(f"asr: {len(recs)} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
