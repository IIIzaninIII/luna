"""Tests models on the held-out real recordings (collect/clips/test, never used in training).

usage (livekit-wakeword interpreter):
  python -I -X utf8 test_real.py name=path.onnx [name=path.onnx ...]
For each model: hits per session (isolated positives and run-on sentences), confusables that fire and
firings on the ambient chunks, at several thresholds. Uses the max score of each clip, with 1 s of silence
before (model warm-up) and nothing after (a run-on sentence gets no free pause).
Writes test_real.json next to this file.
"""
import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
from livekit.wakeword import WakeWordModel

HERE = Path(__file__).resolve().parent
TEST = HERE.parent / "collect" / "clips" / "test"
THRESHOLDS = (0.3, 0.4, 0.45, 0.5, 0.6)  # 0.45 is the one in use
BLOCK = 1280


def max_score(model, audio):
    x = np.concatenate([np.zeros(16000, np.int16), audio])
    x = np.pad(x, (0, -len(x) % BLOCK))
    model.reset() if hasattr(model, "reset") else None
    return max(max(model.predict(x[i:i + BLOCK]).values()) for i in range(0, len(x), BLOCK))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    models = dict(a.split("=", 1) for a in sys.argv[1:])
    items = json.loads((TEST / "test.json").read_text(encoding="utf-8"))
    everything = {}
    for name, path in models.items():
        scores = []
        for it in items:
            with wave.open(str(TEST / it["file"]), "rb") as w:
                audio = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            m = WakeWordModel(models=[path])  # a new one per clip: no state carried from one clip to the next
            scores.append(max_score(m, audio))
        groups = defaultdict(list)
        for it, n in zip(items, scores):
            if it["label"] == 1:
                groups[("run-on" if it.get("run_on") else it["session"])].append(n)
            elif it["category"] == "adversarial":
                groups["confusables"].append(n)
            else:
                groups["ambient (4 s each)"].append(n)
        res = {}
        print(f"\n== {name}  ({path})")
        for g in sorted(groups, key=lambda k: (k.startswith(("confus", "ambient")), k)):
            v = np.array(groups[g])
            res[g] = {"n": len(v), **{str(t): int((v >= t).sum()) for t in THRESHOLDS}}
            print(f"  {g:<22} n={len(v):<4}" + "".join(f"  @{t}: {int((v >= t).sum()):>3}" for t in THRESHOLDS))
        pos = np.array([n for it, n in zip(items, scores) if it["label"] == 1])
        res["ALL POSITIVES"] = {"n": len(pos), **{str(t): int((pos >= t).sum()) for t in THRESHOLDS}}
        print(f"  {'ALL POSITIVES':<22} n={len(pos):<4}"
              + "".join(f"  @{t}: {(pos >= t).mean():>4.0%}" for t in THRESHOLDS))
        conf = sorted(((n, it["text"]) for it, n in zip(items, scores) if it["category"] == "adversarial"),
                      reverse=True)
        print("  highest-scoring confusables:", ", ".join(f"{t} {n:.2f}" for n, t in conf[:6]))
        res["scores"] = {it["file"]: round(float(n), 4) for it, n in zip(items, scores)}
        everything[name] = res
    (HERE / "test_real.json").write_text(json.dumps(everything, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
