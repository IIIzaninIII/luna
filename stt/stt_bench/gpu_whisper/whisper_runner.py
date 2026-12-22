"""Same job, input and output as stt_runner, for Whisper on the GPU through faster-whisper.

The `beam` and `compute` options are the ones that change the text; the rest keeps one short command per call.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

NVIDIA = Path(__file__).resolve().parent / ".venv/Lib/site-packages/nvidia"
for folder in NVIDIA.glob("*/bin"):  # CTranslate2 loads cuBLAS and cuDNN by name
    os.add_dll_directory(str(folder))
    os.environ["PATH"] = f"{folder};{os.environ['PATH']}"

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--model", "--list", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--pause", type=float, default=0)
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--compute", default="int8_float16")
    o = parser.parse_args()

    start = time.perf_counter()
    model = WhisperModel(o.model, device="cuda", compute_type=o.compute, cpu_threads=o.threads, local_files_only=True)
    load_ms = (time.perf_counter() - start) * 1e3

    def transcribe(audio: np.ndarray) -> str:
        segments, _ = model.transcribe(audio, language="pt", beam_size=o.beam, temperature=0.0,
                                       condition_on_previous_text=False, without_timestamps=True)
        return "".join(s.text for s in segments).strip()

    start = time.perf_counter()
    transcribe(np.zeros(32_000, dtype=np.float32))
    first_ms = (time.perf_counter() - start) * 1e3

    with open(o.out, "w", encoding="utf-8", newline="\n") as out:
        print(json.dumps({"load_ms": load_ms, "first_ms": first_ms, "threads": o.threads, "gpu": True}), file=out)
        for item in map(json.loads, filter(str.strip, open(o.list, encoding="utf-8"))):
            audio, rate = sf.read(item["wav"], dtype="float32")
            if rate != 16_000 or audio.ndim != 1:
                raise SystemExit(f"{item['wav']}: expected 16 kHz mono")
            time.sleep(o.pause)
            times = []
            for _ in range(o.repeat):
                start = time.perf_counter()
                text = transcribe(audio)
                times.append((time.perf_counter() - start) * 1e3)
            print(json.dumps({"id": item["id"], "text": text, "ms": statistics.median(times), "ms_new": times[0],
                              "audio_s": len(audio) / 16_000}, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
