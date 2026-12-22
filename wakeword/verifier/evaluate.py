"""Phase D, step 2: runs both voice models and both Whispers on every event from prepare.py and writes
data/evaluation.json (similarity for each voice model, transcript from each Whisper and timings). The
summary and the choice of cut-offs are in summarize.py.

usage (sherpa-onnx interpreter, without -I so the script folder is on the path): python -X utf8 evaluate.py
"""
import json
import sys
import time

from verify import DATA, VOICES, WHISPERS, Text, Voice, read_wav


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    events = json.loads((DATA / "events.json").read_text(encoding="utf-8"))
    audios = [read_wav(DATA / "events" / e["file"]) for e in events]
    for name in VOICES:
        v, t0 = Voice(name), time.perf_counter()
        for e, a in zip(events, audios):
            e[f"voice_{name}"] = round(v.similarity(a), 4)
        print(f"voice {name}: {(time.perf_counter() - t0) / len(events) * 1e3:.0f} ms per event", flush=True)
    for name in WHISPERS:
        w, t0 = Text(name), time.perf_counter()
        for e, a in zip(events, audios):
            e[f"txt_{name}"] = w.transcribe(a)
        print(f"whisper {name}: {(time.perf_counter() - t0) / len(events) * 1e3:.0f} ms per event", flush=True)
    (DATA / "evaluation.json").write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
