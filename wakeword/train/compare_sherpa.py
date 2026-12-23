"""Baseline: sherpa-onnx open-vocabulary keyword spotting for "ei luna", with no training.

The sherpa-onnx KWS model (zipformer gigaspeech 3.3M, English) detects any phrase written with its BPE
tokens. "ei luna" is written with English spellings (e.g. "HEY LUNA"). The spelling is chosen on the
training clips (collect/parquet_real), never on the test sets. Then the same tests as r2 are run:
  - T3: 16.4 h of Portuguese speech (MLS pt), false alarms per hour;
  - old T4 (perto = near, tv, baixo = quiet, confusas = confusables): hit = a trigger within 4.5 s of the prompt;
  - held-out real clips (collect/clips/test), each with 1 s of silence before and 1 s after (sherpa needs
    the tail to flush its decoder; r2's test_real.py gets nothing after, so this favors sherpa a little).
sherpa gives triggers, not scores, so each keyword threshold is a separate run.

usage (sherpa-onnx interpreter, without -I so multiprocessing finds this file):
  <livekit python> -X utf8 compare_sherpa.py dump                    training clips to collect/clips_train (needs pyarrow)
  python -X utf8 compare_sherpa.py tune "HEY LUNA" "A LUNA" ...       spelling choice on training clips
  python -X utf8 compare_sherpa.py run "HEY LUNA" --thresholds 0.1,0.2,0.3 [--workers 14]
Writes train/sherpa_baseline/sherpa_ei_luna.json (run) or prints a table (tune). See train/sherpa_baseline/RESULTS.md.
"""
import io
import json
import os
import sys
import tempfile
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASE = REPO.parents[1]
KWS = BASE / "sherpa-onnx" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
SUF = "epoch-12-avg-2-chunk-16-left-64.int8.onnx"
T3 = BASE / "fontes" / "testes" / "dados" / "t3" / "wav"
T4 = BASE / "fontes" / "testes" / "dados" / "t4_ei_luna"
TEST = REPO / "collect" / "clips" / "test"
PARQUET = REPO / "collect" / "parquet_real" / "data"
RATE, BLOCK, INTERVAL, WINDOW = 16000, 1600, 2.0, 4.5


def read_wav(p):
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def keywords_file(spellings, threshold):
    import sherpa_onnx
    toks = sherpa_onnx.text2token(list(spellings), tokens=str(KWS / "tokens.txt"),
                                  tokens_type="bpe", bpe_model=str(KWS / "bpe.model"))
    f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
    f.write("".join(" ".join(t) + f" :1.0 #{threshold} @EI_LUNA\n" for t in toks))
    f.close()
    return f.name


def spotter(spellings, threshold):
    import sherpa_onnx
    keywords = keywords_file(spellings, threshold)
    try:
        return sherpa_onnx.KeywordSpotter(
            tokens=str(KWS / "tokens.txt"), encoder=str(KWS / f"encoder-{SUF}"),
            decoder=str(KWS / f"decoder-{SUF}"), joiner=str(KWS / f"joiner-{SUF}"),
            keywords_file=keywords, num_threads=1, keywords_threshold=threshold)
    finally:
        os.unlink(keywords)  # only read while it opens


def triggers(kws, audio, tail_s=1.0):
    """Trigger times (s, end of the block where it fired), with the 2 s minimum interval like the engine."""
    st = kws.create_stream()
    x = np.concatenate([audio, np.zeros(int(tail_s * RATE), np.int16)]).astype(np.float32) / 32768
    out, last = [], -1e9
    for i in range(0, len(x), BLOCK):
        st.accept_waveform(RATE, x[i:i + BLOCK])
        while kws.is_ready(st):
            kws.decode_stream(st)
            if kws.get_result(st):
                t = (i + BLOCK) / RATE
                if t - last >= INTERVAL:
                    out.append(round(t, 2))
                    last = t
                kws.reset_stream(st)
    return out


def job(args):
    """One (spellings, threshold, kind, path) unit, run in a worker process."""
    spellings, threshold, kind, path = args
    kws = spotter(spellings, threshold)
    if kind == "clip":
        audio = np.concatenate([np.zeros(RATE, np.int16), read_wav(path)])
        return threshold, kind, path, triggers(kws, audio)
    audio = read_wav(path)
    t0 = time.perf_counter()
    d = triggers(kws, audio, tail_s=0.0)
    return threshold, kind, path, {"det": d, "s": len(audio) / RATE, "cpu_s": time.perf_counter() - t0}


CLIPS = REPO / "collect" / "clips_train"  # git ignores it: it is the owner's voice


def dump():
    """Writes the training clips (r0, no splices) as WAVs + labels.json; run with the livekit interpreter."""
    import pyarrow.parquet as pq
    import soundfile as sf
    CLIPS.mkdir(exist_ok=True)
    labels = []
    for f in sorted(PARQUET.glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            if not r["id"].endswith("-r0") or "splice" in r["id"] or "emenda" in r["id"] or r["category"] == "speech":
                continue
            audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
            name = r["id"] + ".wav"
            with wave.open(str(CLIPS / name), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
                w.writeframes(audio.tobytes())
            labels.append({"file": name, "label": r["label"], "text": r["text"]})
    (CLIPS / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    print(f"{len(labels)} clips in {CLIPS}")


def training_clips():
    labels = json.loads((CLIPS / "labels.json").read_text(encoding="utf-8"))
    pos = [(x["text"], read_wav(CLIPS / x["file"])) for x in labels if x["label"] == 1]
    neg = [(x["text"], read_wav(CLIPS / x["file"])) for x in labels if x["label"] == 0]
    return pos, neg


def tune(spellings, ths=(0.1, 0.2, 0.3)):
    pos, neg = training_clips()
    print(f"training clips: {len(pos)} positives, {len(neg)} negatives (confusables + ambient)")
    print(f"{'spelling':<16}" + "".join(f"  @{t}: pos  neg" for t in ths))
    for s in spellings:
        row = f"{s:<16}"
        for t in ths:
            kws = spotter([s], t)
            p = sum(bool(triggers(kws, np.concatenate([np.zeros(RATE, np.int16), a]))) for _, a in pos)
            n = sum(bool(triggers(kws, np.concatenate([np.zeros(RATE, np.int16), a]))) for _, a in neg)
            row += f"  {p / len(pos):>9.0%} {n:>4}"
        print(row, flush=True)


def summarize(thr, res, items):
    out = {}
    hours = sum(v["s"] for v in res["t3"].values()) / 3600
    fa = sum(len(v["det"]) for v in res["t3"].values())
    out["t3"] = {"hours": round(hours, 2), "fa": fa, "fa_h": round(fa / hours, 2),
                 "ms_per_s": round(1000 * sum(v["cpu_s"] for v in res["t3"].values()) / (hours * 3600), 2)}
    t4 = {}
    for c in ("perto", "tv", "baixo", "confusas"):
        meta = json.loads((T4 / f"{c}.json").read_text(encoding="utf-8"))
        det = res["t4"][c]["det"]
        hit = [any(a <= t < a + WINDOW for t in det) for a in meta["avisos_s"]]
        outside = sum(not any(a <= t < a + WINDOW for a in meta["avisos_s"]) for t in det)
        if c == "confusas":  # utterance 0 was "ei luna" said by mistake: counted out (out of 19)
            t4["confusables"] = {"fired": sum(hit[1:]), "of": len(hit) - 1,
                                 "which": [meta["falas"][i] for i, h in enumerate(hit) if h and i]}
        else:
            t4[{"perto": "near", "baixo": "quiet"}.get(c, c)] = {"hits": sum(hit), "of": len(hit), "outside": outside}
    out["t4"] = t4
    groups = {"positives": [0, 0], "tv": [0, 0], "run_on": [0, 0], "confusables": [0, 0], "ambient": [0, 0]}
    fired_conf = []
    for it in items:
        f = bool(res["clips"][it["file"]])
        keys = (["positives"] + (["tv"] if it["session"] in ("tv", "tv_alta", "tv_alta2") else [])
                + (["run_on"] if it.get("run_on") else [])) if it["label"] == 1 else \
               (["confusables"] if it["category"] == "adversarial" else ["ambient"])
        for k in keys:
            groups[k][0] += f
            groups[k][1] += 1
        if f and it["category"] == "adversarial":
            fired_conf.append(it["text"])
    out["held_out"] = {k: {"fired": a, "of": b} for k, (a, b) in groups.items()}
    out["held_out"]["confusables_fired"] = fired_conf
    return out


def run(spellings, thresholds, workers):
    items = json.loads((TEST / "test.json").read_text(encoding="utf-8"))
    jobs = []
    for t in thresholds:
        jobs += [(spellings, t, "t3", str(p)) for p in sorted(T3.glob("*.wav"))]
        jobs += [(spellings, t, "t4", str(T4 / f"{c}.wav")) for c in ("perto", "tv", "baixo", "confusas")]
        jobs += [(spellings, t, "clip", str(TEST / it["file"])) for it in items]
    raw = {t: {"t3": {}, "t4": {}, "clips": {}} for t in thresholds}
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for n, (t, kind, path, r) in enumerate(ex.map(job, jobs, chunksize=4), 1):
            p = Path(path)
            if kind == "t3":
                raw[t]["t3"][p.name] = r
            elif kind == "t4":
                raw[t]["t4"][p.stem] = r
            else:
                raw[t]["clips"][p.name] = r
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    summary = {str(t): summarize(t, raw[t], items) for t in thresholds}
    for t, s in summary.items():
        h, t4 = s["held_out"], s["t4"]
        print(f"@{t}: T3 {s['t3']['fa_h']} FA/h | T4 near {t4['near']['hits']}/20 tv {t4['tv']['hits']}/20 "
              f"quiet {t4['quiet']['hits']}/20 confusables {t4['confusables']['fired']}/19 | held-out "
              f"{h['positives']['fired']}/{h['positives']['of']} (tv {h['tv']['fired']}/{h['tv']['of']}, "
              f"run-on {h['run_on']['fired']}/{h['run_on']['of']}), confusables {h['confusables']['fired']}/"
              f"{h['confusables']['of']}, ambient {h['ambient']['fired']}/{h['ambient']['of']} "
              f"| {s['t3']['ms_per_s']} ms/s")
    (HERE / "sherpa_baseline" / "sherpa_ei_luna.json").write_text(json.dumps(
        {"spellings": spellings, "model": KWS.name, "summary": summary,
         "raw": {str(t): {"t3": {k: v["det"] for k, v in r["t3"].items()},
                          "t4": {k: v["det"] for k, v in r["t4"].items()}, "clips": r["clips"]}
                 for t, r in raw.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, *rest = sys.argv[1:]
    opts = {rest[i]: rest[i + 1] for i in range(len(rest) - 1) if rest[i].startswith("--")}
    spellings = [a for i, a in enumerate(rest) if not a.startswith("--") and (i == 0 or not rest[i - 1].startswith("--"))]
    if cmd == "dump":
        dump()
    elif cmd == "tune":
        tune(spellings, [float(x) for x in opts.get("--thresholds", "0.1,0.2,0.3").split(",")])
    else:
        run(spellings, [float(x) for x in opts.get("--thresholds", "0.25").split(",")], int(opts.get("--workers", 14)))


if __name__ == "__main__":
    main()
