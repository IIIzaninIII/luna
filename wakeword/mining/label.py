r"""Phase C: listen to and label the clips saved by the engine's mining mode (luna_engine --mine).

Run (in PowerShell, from the mining folder):
    ..\..\..\openwakeword\.venv\Scripts\python.exe -I -X utf8 label.py             (labels what is left)
    ..\..\..\openwakeword\.venv\Scripts\python.exe -I -X utf8 label.py --summary   (summary only)
Options: --dir D (default: captures, next to this file), --all (also the clips that did not fire;
by default only the firings, which are what matters for false alarms).
The summary also gives the false alarms per hour at other thresholds. There is no number for a threshold with
unlabeled clips above it (--all labels them too), nor below the engine's --collect, where nothing was saved.

For every clip (3 s before and 1 s after the high score) it plays the audio and asks:
  c = correct (you said "ei luna")   f = false (you did not)   r = repeat   s = skip   q = quit
Answers go to labels.jsonl (you can stop and resume later). The audio stays on your disk only.
"""
import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def read_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def summary(folder):
    lines = read_jsonl(folder / "events.jsonl")
    labels = {r["file"]: r["label"] for r in read_jsonl(folder / "labels.jsonl")}
    audio = defaultdict(float)  # per engine session: the largest audio time seen
    thresholds = sorted({l["threshold"] for l in lines if l.get("start")})
    for l in lines:
        if "session" in l:
            audio[l["session"]] = max(audio[l["session"]], l["audio_s"])
    hours = sum(audio.values()) / 3600
    ev = [l for l in lines if "file" in l]
    fired = [e for e in ev if e["fired"]]
    print(f"\nAudio heard: {hours:.2f} h in {len(audio)} engine session(s); threshold(s) {thresholds}")
    print(f"Clips saved: {len(ev)} (firings: {len(fired)})")
    for name, group in (("firings", fired), ("below threshold", [e for e in ev if not e["fired"]])):
        c = sum(labels.get(e["file"]) == "correct" for e in group)
        f = sum(labels.get(e["file"]) == "false" for e in group)
        none = sum(e["file"] not in labels or labels[e["file"]] == "skip" for e in group)
        print(f"  {name:<16} correct {c:>4}  false {f:>4}  unlabeled {none:>4}")
    f_fired = sum(labels.get(e["file"]) == "false" for e in fired)
    if hours > 0:
        print(f"Labeled false alarms: {f_fired} in {hours:.2f} h = {f_fired / hours:.2f} per hour")
    # false alarms per threshold, only where the count is whole: every clip above it was saved and has a label
    collect = max((l["collect"] for l in lines if l.get("start")), default=0)

    def false_alarms(threshold):
        if threshold < collect:
            return "below --collect"
        found = [labels.get(e["file"], "skip") for e in ev if e["max_score"] >= threshold]
        return f"{found.count('skip')} unlabeled" if "skip" in found else f"{found.count('false') / hours:.2f}/h"

    if ev and hours > 0:
        print("At threshold:", "  ".join(f"{t}: {false_alarms(t)}" for t in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6)))


def play(path):
    import numpy as np
    import sounddevice as sd
    with wave.open(str(path), "rb") as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        rate = w.getframerate()
    sd.play(a, rate)
    sd.wait()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(option("--dir", HERE / "captures"))
    if not (folder / "events.jsonl").exists():
        print(f"Nothing mined yet in {folder}.")
        return
    if "--summary" in sys.argv:
        summary(folder)
        return
    done = {r["file"] for r in read_jsonl(folder / "labels.jsonl") if r["label"] != "skip"}
    ev = [l for l in read_jsonl(folder / "events.jsonl") if "file" in l and l["file"] not in done]
    if "--all" not in sys.argv:
        ev = [e for e in ev if e["fired"]]
    ev.sort(key=lambda e: (not e["fired"], -e["max_score"]))
    print(f"{len(ev)} clip(s) to label. c = correct, f = false, r = repeat, s = skip, q = quit")
    with (folder / "labels.jsonl").open("a", encoding="utf-8") as out:
        for i, e in enumerate(ev, 1):
            print(f"\n[{i}/{len(ev)}] {e['time']}  score {e['max_score']:.2f}{'  (fired)' if e['fired'] else ''}")
            while True:
                play(folder / e["file"])
                r = input("   c / f / r / s / q ? ").strip().lower()[:1]
                if r != "r":
                    break
            if r == "q":
                break
            label = {"c": "correct", "f": "false"}.get(r, "skip")
            out.write(json.dumps({"file": e["file"], "label": label, "max_score": e["max_score"]},
                                 ensure_ascii=False) + "\n")
            out.flush()
    summary(folder)


if __name__ == "__main__":
    main()
