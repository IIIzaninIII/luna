"""Joins the generated WAVs + ASR transcripts into a Parquet dataset in the wakeword-bench format.

Run with the livekit-wakeword interpreter (installs nothing into it):
  ..\\..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 build_parquet.py

Outputs: output/data/train-*.parquet, output_test/data/test-*.parquet (separate voices), samples/*.wav and
output_wav/summary.json (counts and drop reasons, for REPORT.md).

Timestamps (energy in 10 ms frames, threshold = peak - 30 dB):
- onset_s/offset_s: start/end of the whole utterance (training uses offset_s as the end of the confusables);
- phrase_onset_s/phrase_offset_s: the wake word. In isolated forms = the whole utterance. In "ei luna, <command>"
  the end is the start of the first pause (>= 50 ms) after 0.3 s, accepted only if it matches the end of "luna"
  given by Whisper (±0.25 s); positives that do not match are dropped (training labels by the end of the word).
"""
from __future__ import annotations

import difflib
import json
import math
import random
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from livekit_wakeword_bench.dataset import SCHEMA, ShardWriter

HERE = Path(__file__).resolve().parent
WAVS = HERE / "output_wav"
SR = 16000
FRAME = 160  # 10 ms
WAKE = "ei luna"

# 10% of the voices go to the test set (voices never seen in training). Kokoro pm_santa is in no mix and
# Piper jeff is a speaker of its own; the XTTS ones are drawn among those that passed quality control.
TEST_FIXED = {("kokoro", "pm_santa"), ("piper", "pt_BR-jeff-medium")}
N_TEST_XTTS = 5
# a whole voice is dropped if less than this fraction of its positives passes the ASR (a TTS that cannot say "luna")
MIN_VOICE_ACCURACY = 0.25
PROVIDER = {"kokoro": "kokoro-local", "piper": "piper-local", "xtts": "xtts-local", "f5": "f5-local"}


def origin(key: tuple[str, str]) -> tuple[str, str]:
    """An F5 clone of an XTTS speaker counts as that speaker when splitting train/test."""
    p, v = key
    return ("xtts", v[3:]) if p == "f5" and v.startswith("f5:") else key


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


RE_EI_LUNA = re.compile(r"\b(ei|hey|hei|e|i|oi|ai|ey)\s*luna\b")  # Whisper sometimes merges them: "Eluna"
RE_LUNA = re.compile(r"\b(e|ei|i|hei)?luna\b")
RE_NO_EI = re.compile(r"^luna\b|\b(olha|a|o|da|na)\s+luna\b")


def db(x: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(x, 1e-6))


def energy(a: np.ndarray) -> np.ndarray:
    n = len(a) // FRAME
    q = a[: n * FRAME].reshape(n, FRAME).astype(np.float64)
    return db(np.sqrt((q ** 2).mean(axis=1)))


def edges(e: np.ndarray) -> tuple[int, int, float]:
    thr = e.max() - 30
    above = np.flatnonzero(e > thr)
    return int(above[0]), int(above[-1]) + 1, thr


def first_pause(e: np.ndarray, start: int, end: int, thr: float, after_s: float = 0.3, min_q: int = 5) -> int | None:
    """Index of the frame where the first pause of >= min_q frames starts, after start + after_s."""
    below = e < thr + 6  # a comma pause in TTS is rarely digital silence
    k = start + int(after_s * 100)
    run = 0
    for i in range(k, end):
        run = run + 1 if below[i] else 0
        if run >= min_q:
            return i - run + 1
    return None


def pause_before(e: np.ndarray, start: int, until: int, thr: float, min_q: int = 5) -> int | None:
    """End of the last pause (>= min_q frames) before frame `until`."""
    below = e < thr + 6
    run, last = 0, None
    for i in range(start, min(until, len(e))):
        run = run + 1 if below[i] else 0
        if run >= min_q and (i + 1 >= len(e) or not below[i + 1]):
            last = i + 1
    return last


def asr_word_end(words: list, target: str, first: bool = True) -> tuple[float, float] | None:
    target = norm(target)
    found = [(s, e) for w, s, e, _ in words
             if target in norm(w).split() or (target == "luna" and RE_LUNA.search(norm(w)))]
    if not found:
        return None
    return found[0] if first else found[-1]


def load() -> tuple[list[dict], dict]:
    recs = []
    for f in sorted(WAVS.glob("*.jsonl")):
        if f.stem in ("asr", "timings"):
            continue
        recs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    asr = {}
    if (WAVS / "asr.jsonl").exists():
        for l in (WAVS / "asr.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                asr[r["id"]] = r
    return recs, asr


def evaluate(r: dict, a: np.ndarray, asr: dict | None) -> tuple[dict | None, str]:
    """Returns (timestamps, "") or (None, drop reason)."""
    if len(a) < SR * 0.2 or not np.isfinite(a).all() or np.abs(a).max() < 1e-3:
        return None, "empty/short audio"
    e = energy(a)
    start, end, thr = edges(e)
    dur = (end - start) / 100
    if dur < 0.25:
        return None, "utterance too short"
    lim = 1.2 + 0.09 * len(r["text"]) / r["speed"]
    if dur > lim:
        return None, "utterance too long (hallucination)"
    if asr is None:
        return None, "no transcript"
    ht, tt = norm(asr["text"]), norm(r["text"])
    sim = difflib.SequenceMatcher(None, ht, tt).ratio()
    pos = r["label"] == 1
    if not ht:
        return None, "ASR heard nothing"
    if pos:
        if not RE_LUNA.search(ht):
            return None, "ASR did not hear 'luna'"
        if RE_NO_EI.search(ht):  # the TTS swallowed the "ei": that is the confusable "luna", not the wake word
            return None, "ASR heard 'luna' without 'ei'"
        if sim < 0.5:
            return None, "heard text differs"
    else:
        if RE_EI_LUNA.search(ht) and not RE_EI_LUNA.search(tt):
            return None, "ASR heard 'ei luna' in a confusable"
        if sim < 0.3:
            return None, "heard text differs"
    m = {"onset": start / 100, "offset": end / 100, "p_on": start / 100, "p_off": end / 100, "sim": round(sim, 3)}
    form = r["text_form"]
    if form == "carrier_suffix":
        last = r["phrase"].split()[-1]
        w = asr_word_end(asr["words"], last, first=True)
        # the pause we look for is the one after "luna" (in "Ei, Luna, ..." there is another one after "Ei,")
        after = max(0.3, (w[0] + 0.1) - start / 100) if w else 0.3
        g = first_pause(e, start, end, thr, after_s=after)
        if g is not None and w is not None and abs(g / 100 - w[1]) <= 0.25:
            m["p_off"] = g / 100
        elif pos:
            return None, "uncertain end of 'luna' in the sentence"
        else:
            m["p_off"] = g / 100 if g is not None else (w[1] if w else math.nan)
    elif form == "carrier_prefix":
        w = asr_word_end(asr["words"], "ei", first=False) or asr_word_end(asr["words"], "luna")
        if w is None:
            return None, "uncertain start of 'ei luna'"
        k = pause_before(e, start, int(w[0] * 100) + 10, thr)
        m["p_on"] = k / 100 if k is not None else w[0]
    return m, ""


def prepare(a: np.ndarray, m: dict, rng: random.Random) -> tuple[np.ndarray, dict, float]:
    """Trims the silence at both ends (leaves 0.15-0.35 s), draws the level and shifts the timestamps."""
    pre, post = rng.uniform(0.15, 0.35), rng.uniform(0.15, 0.35)
    i0 = int(m["onset"] * SR)
    i1 = int(m["offset"] * SR)
    speech = a[i0:i1]
    out = np.concatenate([np.zeros(int(pre * SR), np.float32), speech, np.zeros(int(post * SR), np.float32)])
    target = rng.uniform(-28, -18)
    rms = math.sqrt(float((speech.astype(np.float64) ** 2).mean()))
    out = out * (10 ** (target / 20) / max(rms, 1e-6))
    peak = float(np.abs(out).max())
    if peak > 0.98:
        out *= 0.98 / peak
    level = 20 * math.log10(math.sqrt(float((out[int(pre * SR): int(pre * SR) + len(speech)].astype(np.float64) ** 2).mean())))
    d = pre - m["onset"]
    new = {k: (m[k] + d if isinstance(m[k], float) and not math.isnan(m[k]) else m[k])
           for k in ("onset", "offset", "p_on", "p_off")}
    new["offset"] = min(new["offset"], len(out) / SR)
    return out.astype(np.float32), new, round(level, 2)


def main() -> None:
    recs, asr = load()
    phon = json.loads((WAVS / "phonemes.json").read_text(encoding="utf-8"))
    dist = {c: v["distance"] for c, v in phon["confusables"].items()}
    print(f"{len(recs)} utterances generated, {len(asr)} transcribed")

    evals, reasons = {}, defaultdict(Counter)
    per_voice = defaultdict(lambda: [0, 0])  # positives: [accepted, total]
    for r in recs:
        a, sr = sf.read(HERE / r["wav"], dtype="float32")
        m, why = evaluate(r, a, asr.get(r["id"]))
        key = (r["provider"], r["voice_id"])
        if r["label"] == 1:
            per_voice[key][1] += 1
            per_voice[key][0] += m is not None
        if m is None:
            reasons[r["provider"]][why] += 1
        else:
            evals[r["id"]] = m
    bad = {k for k, (ok, n) in per_voice.items() if n and ok / n < MIN_VOICE_ACCURACY}

    xtts_voices = sorted({r["voice_id"] for r in recs if r["provider"] == "xtts"} - {v for p, v in bad})
    test = set(TEST_FIXED) | {("xtts", v) for v in random.Random(13).sample(xtts_voices, min(N_TEST_XTTS, len(xtts_voices)))}

    for d in (HERE / "output" / "data", HERE / "output_test" / "data"):
        if d.exists():
            shutil.rmtree(d)
    w_tr = ShardWriter(HERE / "output", "train", SR)
    w_te = ShardWriter(HERE / "output_test", "test", SR)
    counts = defaultdict(Counter)
    samples = []
    for r in recs:
        key = (r["provider"], r["voice_id"])
        if r["id"] not in evals:
            continue
        if key in bad:
            reasons[r["provider"]]["voice dropped (too few good positives)"] += 1
            continue
        in_test = origin(key) in test
        rng = random.Random(r["seed"])
        a, _ = sf.read(HERE / r["wav"], dtype="float32")
        out, m, level = prepare(a, evals[r["id"]], rng)
        neg = r["label"] == 0
        meta = {
            "id": r["id"], "label": r["label"], "category": r["category"], "wake_word": WAKE,
            "text": r["text"], "text_form": r["text_form"], "phrase": r["phrase"],
            "adversarial_distance": dist.get(r["phrase"], -1) if neg else 0,
            "provider": PROVIDER[r["provider"]], "model": r.get("model", ""), "voice_id": r["voice_id"],
            "voice_name": r.get("voice_name", r["voice_id"]), "gender": r.get("gender", ""), "accent": "pt-BR",
            "held_out_voice": in_test, "speed": float(r["speed"]), "level_dbfs": level,
            "onset_s": round(m["onset"], 3), "offset_s": round(m["offset"], 3),
            "phrase_onset_s": round(m["p_on"], 3) if not math.isnan(m["p_on"]) else math.nan,
            "phrase_offset_s": round(m["p_off"], 3) if not math.isnan(m["p_off"]) else math.nan,
            "tts_key": r.get("tts_key", ""), "tts_input": r.get("tts_input", r["text"]),
        }
        assert set(meta) <= set(SCHEMA), set(meta) - set(SCHEMA)
        (w_te if in_test else w_tr).add(out, meta)
        side = "test" if in_test else "train"
        counts[side][f"{r['category']}"] += 1
        counts[side + ":provider"][f"{r['provider']}/{r['category']}"] += 1
        if neg:
            counts[side + ":confusable"][r["phrase"]] += 1
        else:
            counts[side + ":form"][r["text_form"]] += 1
        samples.append((r, out, m))
    w_tr.flush()
    w_te.flush()

    # ~12 samples to listen to: positives from varied voices and the confusables that fire the most today
    sample_dir = HERE / "samples"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir()
    rng = random.Random(5)
    chosen, seen = [], set()
    wanted = ([("positive", "isolated", p) for p in ("kokoro", "piper", "xtts", "xtts")] +
              [("positive", "carrier_suffix", p) for p in ("piper", "xtts")] +
              [("positive", "carrier_prefix", "kokoro")] +
              [("adversarial", c, None) for c in ("ei lua", "ei lona", "ei lula", "ei luma", "aluna")])
    for cat, form_or_phrase, prov in wanted:
        cand = [x for x in samples if x[0]["category"] == cat and x[0]["voice_id"] not in seen
                and (x[0]["text_form"] == form_or_phrase if cat == "positive" else x[0]["phrase"] == form_or_phrase)
                and (prov is None or x[0]["provider"] == prov)]
        if cand:
            r, out, m = rng.choice(cand)
            seen.add(r["voice_id"])
            name = f"{len(chosen) + 1:02d}_{'pos' if r['label'] else 'neg'}_{r['provider']}_{re.sub(r'[^A-Za-z0-9]+', '-', r['voice_id'])}_{re.sub(r'[^a-z0-9]+', '-', norm(r['text']))}.wav"
            sf.write(sample_dir / name, out, SR, subtype="PCM_16")
            chosen.append({"file": name, "text": r["text"], "voice": r["voice_id"], "provider": r["provider"],
                           "word_end_s": round(m["p_off"], 2)})

    summary = {
        "generated": dict(Counter(f"{r['provider']}/{r['category']}" for r in recs)),
        "drops": {p: dict(c) for p, c in reasons.items()},
        "positive_accuracy_per_voice": {f"{p}/{v}": [ok, n] for (p, v), (ok, n) in sorted(per_voice.items())},
        "dropped_voices": sorted(f"{p}/{v}" for p, v in bad),
        "test_voices": sorted(f"{p}/{v}" for p, v in test),
        "counts": {k: dict(c) for k, c in counts.items()},
        "train": {"rows": w_tr.n_rows, "seconds": round(w_tr.seconds, 1)},
        "test": {"rows": w_te.n_rows, "seconds": round(w_te.seconds, 1)},
        "samples": chosen,
    }
    (WAVS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("train", "test", "dropped_voices", "test_voices", "drops")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
