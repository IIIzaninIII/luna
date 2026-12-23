"""Phase D, step 1: builds the "events" the verifier will judge, with the r1 detector at a low threshold.

An event is what the engine would hand to the verifier: the audio in [t − BEFORE, t + AFTER] around the
time t at which r1's score goes above the threshold (with a 2 s minimum interval between triggers, like
the engine's Gate). Sources:
  - train: real training recordings (r0, without the spliced ones), only for tuning cut-offs;
  - held_out: collect/clips/test (never trained on);
  - t4: <project>/fontes/testes/dados/t4_ei_luna (perto = near, tv, baixo = quiet, confusas = confusables),
        recorded on another day;
  - live: the two recordings of the live script (../engine/results);
  - t3: r1's triggers at the threshold over the 16 h of MLS pt (from results/t3_ei_luna_r1_[ab].json);
  - impostors: random chunks of MLS and of the ambient recordings with TV, no detector (voice only).
Writes data/events/*.wav, data/events.json and data/enrollment/*.wav (isolated training positives, to
enroll the voice).
T3, T4 and the T3 results are outside this repository; their file names and JSON keys stay in Portuguese
(resultados = results, nota = score, deteccoes = detections, arquivo = file, avisos_s = prompt times,
falas = utterances).

usage (livekit-wakeword interpreter): python -I -X utf8 prepare.py [--threshold 0.3]
(the threshold has to be one of those in the T3 results)
"""
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from livekit.wakeword import WakeWordModel

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASE = REPO.parents[1]
MODEL = REPO / "models" / "ei_luna_r1.onnx"
RATE, BLOCK = 16000, 1280
BEFORE, AFTER = 2.0, 0.25
INTERVAL = 2.0
DATA = HERE / "data"
T4 = BASE / "fontes" / "testes" / "dados" / "t4_ei_luna"
T3 = BASE / "fontes" / "testes" / "dados" / "t3" / "wav"
RES = BASE / "fontes" / "testes" / "resultados"
LIVE = REPO.parent / "engine" / "results"
TEST = REPO / "collect" / "clips" / "test"
PARQUET = REPO / "collect" / "parquet_real" / "data"


def read_wav(p):
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def write_wav(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(np.asarray(a, np.int16).tobytes())


def scores(audio):
    """r1 score per 80 ms block; the time of each score is the end of the block."""
    m = WakeWordModel(models=[str(MODEL)])
    x = np.pad(audio, (0, -len(audio) % BLOCK))
    return np.array([max(m.predict(x[i:i + BLOCK]).values()) for i in range(0, len(x), BLOCK)])


def triggers(n, threshold):
    ts, last = [], -1e9
    for i, v in enumerate(n):
        t = (i + 1) * BLOCK / RATE
        if v >= threshold and t - last >= INTERVAL:
            ts.append((round(t, 2), float(n[i:i + 6].max())))  # score: peak right after the trigger
            last = t
    return ts


def window(audio, t):
    a, b = int((t - BEFORE) * RATE), int((t + AFTER) * RATE)
    x = audio[max(a, 0):min(b, len(audio))]
    return np.pad(x, (max(-a, 0), max(b - len(audio), 0)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    threshold = float(sys.argv[sys.argv.index("--threshold") + 1]) if "--threshold" in sys.argv else 0.3
    # T3 has no scores, only the triggers at some thresholds: with another one its false alarms would be missing
    t3 = [r for part in "ab" for r in
          json.loads((RES / f"t3_ei_luna_r1_{part}.json").read_text(encoding="utf-8"))["resultados"]]
    key, known = f"{threshold:g}", sorted({k for r in t3 for k in r["nota"]["deteccoes"]})
    if key not in known:
        raise SystemExit(f"--threshold {key}: the T3 results only have {', '.join(known)}")
    events = []

    def new(source, name, audio, t, score, expected, **extra):
        f = f"{source}/{name}_{t:07.2f}.wav"
        write_wav(DATA / "events" / f, window(audio, t))
        events.append({"file": f, "source": source, "t": t, "score": round(score, 4), "expected": expected, **extra})

    # 1. train (real r0 recordings) and voice enrollment
    n_enr = 0
    for f in sorted(PARQUET.glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            if not r["id"].endswith("-r0") or "emenda" in r["id"] or "splice" in r["id"] or r["category"] == "speech":
                continue
            audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
            assert sr == RATE
            name = r["id"][len("real-"):-len("-r0")]
            if r["label"] == 1 and r["text_form"] == "isolated" and r["text"] == "ei luna":
                write_wav(DATA / "enrollment" / f"{name}.wav", audio)
                n_enr += 1
            x = np.concatenate([np.zeros(RATE, np.int16), audio])
            d = triggers(scores(x), threshold)[:1]
            for t, score in d:
                new("train", name, x, t, score, "accept" if r["label"] == 1 else "reject", text=r["text"])
    print(f"enrollment: {n_enr} utterances; train events: {len(events)}")

    # 2. held-out clips
    for it in json.loads((TEST / "test.json").read_text(encoding="utf-8")):
        x = np.concatenate([np.zeros(RATE, np.int16), read_wav(TEST / it["file"])])
        for t, score in triggers(scores(x), threshold)[:1]:
            new("held_out", Path(it["file"]).stem, x, t, score, "accept" if it["label"] == 1 else "reject",
                text=it["text"], session=it["session"], run_on=it.get("run_on", False))

    # 3. old T4 (falas[0] of the confusables is "ei luna" said by mistake: it counts as a positive)
    for c in ("perto", "tv", "baixo", "confusas"):
        meta = json.loads((T4 / f"{c}.json").read_text(encoding="utf-8"))
        audio = read_wav(T4 / f"{c}.wav")
        for t, score in triggers(scores(audio), threshold):
            i = next((k for k, a in enumerate(meta["avisos_s"]) if a <= t < a + 4.5), None)
            if c == "confusas":
                exp, txt = ("accept", "ei luna (list: ei lua)") if i == 0 else ("reject", meta["falas"][i] if i is not None else "?")
            else:
                exp, txt = ("accept", "ei luna") if i is not None else ("reject", "outside the window")
            new("t4", c, audio, t, score, exp, text=txt, session=c, utterance=i)

    # 4. live (positives = near an r1 trigger at 0.4, which were all checked one by one)
    for g in ("live_2", "live_3_v2_tts"):
        audio = read_wav(LIVE / f"{g}.wav")
        ref = json.loads((LIVE / f"{g}_scores_r1.json").read_text(encoding="utf-8"))["results"][0]["score"]["detections"]["0.4"]
        for t, score in triggers(scores(audio), threshold):
            exp = "accept" if any(abs(t - r) < 1.5 for r in ref) else "check"
            new("live", g, audio, t, score, exp, text="")

    # 5. T3: triggers already computed by the harness's scoring script (threshold grid of 0.1)
    n_t3 = 0
    for r in t3:
        ts = r["nota"]["deteccoes"].get(key, [])
        if ts:
            audio = read_wav(T3 / r["arquivo"])
            for t in ts:
                new("t3", Path(r["arquivo"]).stem, audio, t, 0.0, "reject", text="(MLS)")
                n_t3 += 1
    print(f"t3: {n_t3} triggers at {key}")

    # 6. impostors for the voice: random 2.25 s of MLS (one per file, up to 120) and of the ambient with TV
    rng = np.random.default_rng(7)
    for p in sorted(T3.glob("*.wav"))[:120]:
        audio = read_wav(p)
        t = float(rng.uniform(BEFORE + 5, len(audio) / RATE - 5))
        new("impostors", "mls_" + p.stem, audio, round(t, 2), 0.0, "reject", text="(MLS)")
    for p in sorted(TEST.glob("ambiente*.wav")):  # held-out 4 s chunks (silence, TV, music)
        audio = read_wav(p)
        new("impostors", p.stem, audio, round(len(audio) / RATE - AFTER, 2), 0.0, "reject", text="(ambient)")

    (DATA / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(Counter((e["source"], e["expected"]) for e in events))


if __name__ == "__main__":
    main()
