"""Phase F: measures the micro model alone and the micro → r2 cascade with the engine itself (--wav mode),
on the same test batteries as r2: T3 (16.4 h of MLS pt, false alarms/h), T4 (near, TV, quiet, confusables)
and the held-out real recordings (collect/clips/test).

usage (any python with numpy, e.g. the livekit-wakeword one):
  python -I -X utf8 evaluate_cascade.py name=OPTIONS [name=OPTIONS ...]
  e.g.: r2=  micro="--model ..\\models\\ei_luna_r2_micro_audio.onnx"
        c10="--micro ..\\models\\ei_luna_r2_micro_audio.onnx --suspect 0.1"
Options are the engine's (paths relative to this folder). Writes ei_luna_r2_micro/evaluation.json.
The held-out clips go into a single WAV (3 s of silence between clips; score = max within the clip).
T3 and T4 are recordings outside this repository (<project>/fontes/testes/dados); their file names and
JSON keys (avisos_s = prompt times) are kept as they are on disk.
"""
import json
import re
import shlex
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASE = REPO.parents[1]
EXE = REPO.parent / "engine" / "target" / "release" / "luna_engine.exe"
T3 = BASE / "fontes" / "testes" / "dados" / "t3" / "wav"
T4 = BASE / "fontes" / "testes" / "dados" / "t4_ei_luna"
T4_CONDITIONS = {"near": "perto", "tv": "tv", "quiet": "baixo", "confusables": "confusas"}  # label: file name
TEST = REPO / "collect" / "clips" / "test"
OUT = HERE / "ei_luna_r2_micro"
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6)
GAP = 3 * 16000


def run(options, wav, tmp):
    """Per-frame scores (80 ms), ms/s and the standard model's usage (if cascade)."""
    js = tmp / f"{abs(hash((tuple(options), str(wav))))}.json"
    r = subprocess.run([str(EXE), "--wav", str(wav), "--json", str(js), *options],
                       capture_output=True, text=True, encoding="utf-8", cwd=HERE)
    if r.returncode:
        raise RuntimeError(r.stderr or r.stdout)
    res = json.loads(js.read_text(encoding="utf-8"))["results"][0]
    m = re.search(r"awake ([\d.]+)% of the time, (\d+) wake", r.stdout)
    return (np.array(res["scores"], np.float32), res["ms_per_s"],
            (float(m.group(1)), int(m.group(2))) if m else None)


def detections(scores, threshold):
    out, last = [], -1e9
    for k, n in enumerate(scores):
        t = (k + 1) * 0.08
        if n >= threshold and t - last >= 2.0:
            out.append(t)
            last = t
    return out


def build_held_out(tmp):
    items = json.loads((TEST / "test.json").read_text(encoding="utf-8"))
    pieces, windows, pos = [np.zeros(GAP, np.int16)], [], GAP
    for it in items:
        with wave.open(str(TEST / it["file"]), "rb") as w:
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        windows.append((pos, pos + len(a)))
        pieces += [a, np.zeros(GAP, np.int16)]
        pos += len(a) + GAP
    path = tmp / "held_out.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.concatenate(pieces).tobytes())
    return path, items, windows


def evaluate(name, options, held_out, tmp):
    print(f"\n== {name}: luna_engine {' '.join(options) or '(default: r2)'}", flush=True)
    res = {"options": options}
    # T3
    files = sorted(T3.glob("*.wav"))
    with ThreadPoolExecutor(8) as ex:
        t3 = list(ex.map(lambda f: run(options, f, tmp), files))
    hours = sum(len(n) for n, _, _ in t3) * 0.08 / 3600
    fa = {t: sum(len(detections(n, t)) for n, _, _ in t3) for t in THRESHOLDS}
    ms = float(np.mean([m for _, m, _ in t3]))
    usage = [u for _, _, u in t3 if u]
    awake = float(np.mean([u[0] for u in usage])) if usage else None
    wakes_h = sum(u[1] for u in usage) / hours if usage else None
    res["t3"] = {"hours": round(hours, 2), "fa": fa, "fa_h": {t: round(fa[t] / hours, 3) for t in THRESHOLDS},
                 "ms_per_s": round(ms, 2), "awake_pct": awake, "wakes_h": wakes_h,
                 "max_score": round(float(max(n.max() for n, _, _ in t3)), 4)}
    extra = f"; standard awake {awake:.2f}% ({wakes_h:.0f} wakes/h)" if usage else ""
    print(f"  T3 {hours:.2f} h, {ms:.2f} ms/s{extra}, max score {res['t3']['max_score']}")
    print("    FA/h " + "  ".join(f"@{t}: {fa[t] / hours:.2f}" for t in THRESHOLDS))
    # T4
    res["t4"] = {}
    for label, file in T4_CONDITIONS.items():
        meta = json.loads((T4 / f"{file}.json").read_text(encoding="utf-8"))
        scores, _, _ = run(options, T4 / f"{file}.wav", tmp)
        prompts = meta["avisos_s"]
        row = {}
        for t in THRESHOLDS:
            d = detections(scores, t)
            hit = [any(a <= x < a + 4.5 for x in d) for a in prompts]
            if label == "confusables":  # the 1st utterance ("ei lua") was "ei luna" said by mistake: count over 19
                row[t] = sum(hit[1:])
            else:
                row[t] = sum(hit)
        res["t4"][label] = row
        n = 19 if label == "confusables" else len(prompts)
        print(f"  T4 {label:<11} " + "  ".join(f"@{t}: {row[t]:>2}/{n}" for t in THRESHOLDS))
    # held-out clips
    path, items, windows = held_out
    scores, _, _ = run(options, path, tmp)
    t = (np.arange(len(scores)) + 1) * 1280
    maxima = [float(scores[(t > a) & (t <= b + 1280)].max()) for a, b in windows]
    groups = {"positives": [], "tv_alta": [], "confusables": [], "ambient": []}
    for it, m in zip(items, maxima):
        if it["label"] == 1:
            groups["positives"].append(m)
            if it["session"].startswith("tv_alta"):  # loud-TV sessions
                groups["tv_alta"].append(m)
        elif it["category"] == "adversarial":
            groups["confusables"].append(m)
        else:
            groups["ambient"].append(m)
    res["held_out"] = {}
    for g, v in groups.items():
        v = np.array(v)
        res["held_out"][g] = {"n": len(v), **{th: int((v >= th).sum()) for th in THRESHOLDS}}
        print(f"  {g:<11} n={len(v):<4}" + "  ".join(f"@{th}: {int((v >= th).sum()):>3}" for th in THRESHOLDS))
    res["held_out"]["scores"] = {it["file"]: round(m, 4) for it, m in zip(items, maxima)}
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    asked = [a.split("=", 1) for a in sys.argv[1:]]
    OUT.mkdir(exist_ok=True)
    path = OUT / "evaluation.json"
    everything = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    with tempfile.TemporaryDirectory(prefix="evaluate_cascade_") as folder:  # the owner's voice does not stay in %TEMP%
        tmp = Path(folder)
        held_out = build_held_out(tmp)
        for name, ops in asked:
            everything[name] = evaluate(name, shlex.split(ops, posix=False), held_out, tmp)
            path.write_text(json.dumps(everything, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
