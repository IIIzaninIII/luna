"""Quality reference: transcribes the events with the Whisper large-v3-turbo already downloaded for the TTS
phase (faster-whisper, GPU). Adds txt_large and ms_large to data/evaluation.json.

usage: ..\\tts\\.venv\\xtts\\Scripts\\python.exe -I -X utf8 evaluate_large.py
"""
import glob
import json
import os
import sys
import time
import wave
from pathlib import Path

import torch

os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), "lib"))
import numpy as np  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{MODEL.replace('/', '--')}/snapshots/*"))[0]
    m = WhisperModel(snap, device="cuda", compute_type="float16")
    ev = json.loads((DATA / "evaluation.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    for e in ev:
        with wave.open(str(DATA / "events" / e["file"]), "rb") as w:
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        t = time.perf_counter()
        segs, _ = m.transcribe(a, language="pt", beam_size=5, condition_on_previous_text=False, vad_filter=False)
        e["txt_large"] = "".join(s.text for s in segs).strip()
        e["ms_large"] = round((time.perf_counter() - t) * 1e3)
    print(f"large: {(time.perf_counter() - t0) / len(ev) * 1e3:.0f} ms per event")
    (DATA / "evaluation.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
