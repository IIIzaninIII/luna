r"""Cuts the collected recordings into clips and writes a Parquet folder in livekit's bench format.

usage: <livekit venv python> -I -X utf8 cut.py [--input recordings] [--out .] [--repeat 3]

For every prompt, finds the speech by energy in the window [prompt, prompt + period) and cuts from the prompt
(at most 2.4 s before the end of the wake word) to 0.6 s after it. Training uses 2.56 s windows that end
0–0.6 s after the end of the wake word and reads that end from `phrase_offset_s`
(`wakeword_train/loop.py:1-6,108-118`, `data.py:111-125`); short clips are placed in a window of zeros.
- isolated "ei luna": category "positive", label 1.
- "ei luna, <request>" (command session): positive with run-on speech; the end of "ei luna" is estimated as
  speech onset + the median duration of your isolated "ei luna" (energy cannot split the words).
  Phrases with something before "ei luna" go to the test set only.
- splices: every isolated training positive gets a copy with another utterance of yours glued right after it
  (30–150 ms), so the model learns to fire without waiting for silence.
- similar phrases: category "adversarial", label 0.
- ambient sessions: 4 s chunks, category "speech", label 0.
25% of the utterances of each session (fixed draw) and the last quarter of each ambient session are held out
for testing in clips\test\ (WAV + test.json); they never go into the training Parquet.
Training rows are repeated `--repeat` times (training augments each copy differently).
Every run starts over: once everything is cut, the new Parquet files and test clips take the place of those of the run
before, or what is no longer cut would stay in the training. A run that fails, or cuts nothing, leaves them as they were.
"""
import json
import random
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
from livekit_wakeword_bench.dataset import ShardWriter

RATE = 16000
FRAME = 320  # 20 ms
HERE = Path(__file__).resolve().parent


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def pause_level(audio):
    """Level of the pauses over the whole session (the headset's noise gate closes and sits at RMS ~0–1)."""
    q = audio[: len(audio) // FRAME * FRAME].astype(np.float64).reshape(-1, FRAME)
    return float(np.percentile(np.sqrt((q ** 2).mean(axis=1)), 20))


def find_speech(audio, start, end, pause):
    """(onset, end) of the speech in seconds within [start, end), by energy; None if there is none."""
    a = audio[int(start * RATE): int(end * RATE)].astype(np.float64)
    q = a[: len(a) // FRAME * FRAME].reshape(-1, FRAME)
    if not len(q):
        return None
    rms = np.sqrt((q ** 2).mean(axis=1))
    if pause > 3:  # noisy background (TV): your voice in the headset is well above it; keep only the part around the peak
        threshold = max(3 * pause, 0.2 * rms.max(), 6.0)
        above = np.flatnonzero(rms > threshold)
        peak = int(rms.argmax())
        if rms[peak] <= threshold:  # only the background
            return None
        groups = np.split(above, np.flatnonzero(np.diff(above) > 15) + 1)  # bridges gaps up to 300 ms ("ei" … "luna")
        above = next(g for g in groups if g[0] <= peak <= g[-1])
    else:
        threshold = max(3 * pause, 0.12 * np.percentile(rms, 95), 6.0)
        above = np.flatnonzero(rms > threshold)
    if len(above) < 5:  # < 100 ms of speech
        return None
    return start + above[0] * FRAME / RATE, start + (above[-1] + 1) * FRAME / RATE


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src = Path(option("--input", HERE / "recordings"))
    out = Path(option("--out", HERE))
    repeat = int(option("--repeat", 3))
    rng = random.Random("cut")

    # 1st pass: find the utterances, split test and train, measure the duration of the isolated "ei luna"
    sessions, items, lost = [], [], []
    for js in sorted(src.glob("*.json")):
        meta = json.loads(js.read_text(encoding="utf-8"))
        audio = read_wav(js.with_suffix(".wav"))
        sessions.append((meta, audio))
        if not meta["utterances"]:
            continue
        pause = pause_level(audio)
        held = set(random.Random(f"test:{meta['session']}").sample(range(len(meta["utterances"])),
                                                                   k=len(meta["utterances"]) // 4))
        for i, u in enumerate(meta["utterances"]):
            sp = find_speech(audio, u["prompt_s"] + 0.15, u["prompt_s"] + meta["period_s"] - 0.1, pause)
            if sp is None:
                lost.append(f"{meta['session']} #{i + 1} {u['text']!r}")
                continue
            items.append({"meta": meta, "audio": audio, "i": i, "u": u, "on": sp[0], "end": sp[1],
                          "test": i in held or u.get("test_only", False)})
    isolated = [it["end"] - it["on"] for it in items if it["u"]["label"] == 1 and not it["u"].get("run_on")]
    dur_luna = float(np.median(isolated)) if isolated else 0.75
    # an isolated utterance that is too long means the energy picked up noise (TV, music) as well, and the
    # end would be wrong: better to drop it than to teach a word end in the wrong place
    ceiling = max(2.2 * dur_luna, 1.6)
    too_long = [it for it in items if not it["u"].get("run_on") and not 0.3 <= it["end"] - it["on"] <= ceiling]
    lost += [f"{it['meta']['session']} #{it['i'] + 1} {it['u']['text']!r} ({it['end'] - it['on']:.2f} s)"
             for it in too_long]
    items = [it for it in items if it not in too_long]
    # pieces of your own speech (training similar phrases) to splice after the isolated positives
    splice_speech = [it["audio"][int(it["on"] * RATE): int(it["end"] * RATE)] for it in items
                     if it["u"]["label"] == 0 and not it["test"]]

    # 2nd pass: write
    new = out / "clips_new"  # out of the way until it is whole
    shutil.rmtree(new, ignore_errors=True)
    train = ShardWriter(new / "parquet", "train", RATE)
    test_dir = new / "test"
    test_dir.mkdir(parents=True)
    test, counts = [], {}

    def count(cat):
        counts[cat] = counts.get(cat, 0) + 1

    def write_test(name, clip, info):
        with wave.open(str(test_dir / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(clip.tobytes())
        test.append({"file": f"{name}.wav", **info})

    def row(id_, clip, label, cat, text, on, off):
        base = {"id": id_, "label": label, "category": cat, "wake_word": "ei luna", "text": text,
                "phrase": text, "text_form": "isolated", "provider": "real", "voice_id": "user",
                "onset_s": round(on, 4), "offset_s": round(off, 4)}
        if cat == "positive":
            base.update(phrase_onset_s=round(on, 4), phrase_offset_s=round(off, 4))
        for r in range(repeat):
            train.add(clip.astype(np.float32) / 32768, {**base, "id": f"{id_}-r{r}"})

    for it in items:
        meta, audio, u, i = it["meta"], it["audio"], it["u"], it["i"]
        pr, session = u["prompt_s"], meta["session"]
        run_on = bool(u.get("run_on"))
        cat = "positive" if u["label"] == 1 else "adversarial"
        # end of the wake word: from energy; in run-on speech, estimated from the isolated "ei luna" duration
        off = it["on"] + dur_luna if run_on else it["end"]
        c_start = max(off - 2.4, pr - 0.2, 0.0)  # never before the prompt: the previous utterance may be "ei luna"
        c_end = min((it["end"] if run_on else off) + 0.6, pr + meta["period_s"], len(audio) / RATE)
        clip = audio[int(c_start * RATE): int(c_end * RATE)]
        name = f"{session}_{i:03d}"
        if it["test"]:
            write_test(name, clip, {
                "session": session, "label": u["label"], "category": cat, "text": u["text"],
                "style": u["style"], "run_on": run_on, "speech_end_s": round(off - c_start, 4)})
            continue
        row(f"real-{name}", clip, u["label"], cat, u["text"], it["on"] - c_start, off - c_start)
        count("positive (run-on)" if run_on else cat)
        if cat == "positive" and not run_on and splice_speech:  # copy with speech spliced right after
            until = clip[: int((off - c_start) * RATE)]
            gap = np.zeros(int(rng.uniform(0.03, 0.15) * RATE), np.int16)
            rest = np.concatenate([splice_speech[rng.randrange(len(splice_speech))] for _ in range(2)])
            spliced = np.concatenate([until, gap, rest[: int(1.2 * RATE)]])
            row(f"real-{name}-splice", spliced, 1, "positive", "ei luna (spliced)", it["on"] - c_start,
                off - c_start)
            count("positive (splice)")

    for meta, audio in sessions:  # ambient: 4 s chunks, last quarter for testing
        if meta["utterances"]:
            continue
        session, start, n = meta["session"], int(meta["ambient_s"] * RATE), 4 * RATE
        chunks = [audio[k: k + n] for k in range(start, len(audio) - n + 1, n)]
        split = int(len(chunks) * 0.75)
        for k, p in enumerate(chunks):
            if k >= split:
                write_test(f"{session}_{k:04d}", p, {"session": session, "label": 0, "category": "speech",
                                                     "text": "", "style": "ambient", "run_on": False})
                continue
            row(f"real-{session}-{k:04d}", p, 0, "speech", "", 0.0, len(p) / RATE)
            count("speech")

    train.flush()
    if not counts and not test:
        shutil.rmtree(new)
        raise SystemExit(f"nothing to cut in {src}; what was cut before stays as it was")
    (test_dir / "test.json").write_text(json.dumps(test, ensure_ascii=False, indent=1), encoding="utf-8")
    for made, place, kind in ((new / "parquet" / "data", out / "parquet_real" / "data", "train-*.parquet"),
                              (test_dir, out / "clips" / "test", "*.wav")):
        place.mkdir(parents=True, exist_ok=True)
        for old in place.glob(kind):
            old.unlink()
        for f in made.glob("*"):
            f.replace(place / f.name)
    shutil.rmtree(new)
    n_test = {}
    for t in test:
        k = t["category"] + (" (run-on)" if t.get("run_on") else "")
        n_test[k] = n_test.get(k, 0) + 1
    print(f"median duration of the isolated 'ei luna': {dur_luna:.2f} s")
    print(f"train (unique clips, each ×{repeat}): {counts}")
    print(f"held-out test: {n_test}")
    print(f"no speech found ({len(lost)}): " + "; ".join(lost))


if __name__ == "__main__":
    main()
