"""Compares v1, v2 (reduced) and v2_tts on the v1 bench test set and on the test set of new local TTS voices.

  ..\\..\\..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 evaluate.py
Writes evaluation.json here. Only reads the datasets (load_bench, without the cache that deletes Parquet on Windows).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from livekit_wakeword_bench import benchmark

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO.parents[1]
MODELS = {
    "v1": BASE / "treino" / "ei_luna" / "ei_luna.onnx",          # earlier runs, outside this repository
    "v2": BASE / "treino" / "ei_luna_v2" / "ei_luna_v2.onnx",
    "v2_tts": HERE / "ei_luna_v2_tts.onnx",
}
DATASETS = {
    "test_v1 (LiveKit bench)": Path.home() / ".cache" / "livekit-wakeword" / "datasets" / "ei_luna" / "test",
    "local_tts_test (10 new voices)": REPO / "tts" / "output_test",
}
THRESHOLDS = (0.3, 0.5, 0.7, 0.8, 0.9)


def per_phrase(res) -> dict:
    """Recall and firings per confusable at several thresholds, from the max score per clip."""
    out = {}
    df = res.frame()
    acc = defaultdict(lambda: defaultdict(int))
    for _, r in df.iterrows():
        if r["label"] == 1:
            k = "POSITIVES"
        elif r["category"] == "adversarial":
            k = str(r["phrase"])
        else:
            continue
        acc[k]["n"] += 1
        for t in THRESHOLDS:
            acc[k][str(t)] += bool(r["max_score"] >= t)
    for k, d in acc.items():
        out[k] = {"n": d["n"], **{t: round(d[t] / d["n"], 3) for t in map(str, THRESHOLDS)}}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    everything = {}
    for ds, d in DATASETS.items():
        for name, m in MODELS.items():
            res = benchmark(str(m), d, split="test", workers=4, progress=False)
            s = res.summary()
            s.pop("curve", None)
            a = s["at_threshold"]
            everything[f"{ds} | {name}"] = {"summary": s, "per_phrase": per_phrase(res)}
            print(f"{ds:<34} {name:<7} score {s['score']:.3f}  @0.5: recall {a['recall']:.3f}  "
                  f"FA/h {a['fpph']:.2f}  confusables accepted {a['adversarial_false_accept_rate']:.1%}", flush=True)
    (HERE / "evaluation.json").write_text(json.dumps(everything, ensure_ascii=False, indent=1, default=str),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
