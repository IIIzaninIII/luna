"""Scores out/accuracy/*.jsonl and out/latency.json: prints the tables and writes them to RESULTS.md.

Usage: uv run python score.py [--errors CANDIDATE]     (--errors lists its wrong commands; stays on screen)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from normalize import normalize, references, strip_accents

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "out"
BOOTSTRAP = 5000


def edits(ref: list[str] | str, hyp: list[str] | str) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diagonal, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (r != h))
    return row[-1]


def score_clip(ref: str, text: str) -> dict:
    hyp = normalize(text)
    words = hyp.split()
    best = min(references(ref), key=lambda r: edits(r.split(), words) / max(1, len(r.split())))
    loose = min(edits(strip_accents(r).split(), strip_accents(hyp).split()) for r in references(ref))
    return {
        "edits": edits(best.split(), words),
        "words": len(best.split()),
        "edits_no_accent": loose,
        "char_edits": edits(best, hyp),
        "chars": len(best),
        "hyp_words": len(words),
        "exact": hyp == best,
        "hyp": hyp,
        "best_ref": best,
    }


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load(set_: str) -> dict[str, list[dict]]:
    items = {r["id"]: r for r in jsonl(DATA / f"{set_}.jsonl")}
    runs = {}
    for path in sorted((OUT / "accuracy").glob(f"*.{set_}.jsonl")):
        rows = [r for r in jsonl(path) if "id" in r]
        if {r["id"] for r in rows} != set(items):
            raise SystemExit(f"{path.name} does not match data/{set_}.jsonl: run it again")
        runs[path.name.removesuffix(f".{set_}.jsonl")] = [
            {**items[r["id"]], **r, **score_clip(items[r["id"]]["ref"], r["text"])} for r in rows
        ]
    return runs


def wer(rows: list[dict], key: str = "edits", size: str = "words") -> float:
    return 100 * sum(r[key] for r in rows) / max(1, sum(r[size] for r in rows))


def exact(rows: list[dict]) -> float:
    return 100 * float(np.mean([r["exact"] for r in rows]))


def by_sentence(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted({r["sentence"] for r in rows})
    total = lambda k, f: sum(r[f] for r in rows if r["sentence"] == k)  # noqa: E731
    return np.array([total(k, "edits") for k in keys]), np.array([total(k, "words") for k in keys])


def interval(rows: list[dict], other: list[dict] | None = None) -> tuple[float, float]:
    """95% bootstrap interval of the WER, or of the WER difference to `other`. Whole sentences are resampled:
    the takes and noises of one sentence are not independent."""
    e, w = by_sentence(rows)
    pick = np.random.default_rng(0).integers(len(e), size=(BOOTSTRAP, len(e)))
    values = e[pick].sum(1) / w[pick].sum(1)
    if other is not None:
        e2, w2 = by_sentence(other)
        values = values - e2[pick].sum(1) / w2[pick].sum(1)
    low, high = np.percentile(100 * values, [2.5, 97.5])
    return float(low), float(high)


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def report() -> str:
    runs = load("commands")
    order = sorted(runs, key=lambda c: wer(runs[c]))
    best = order[0]
    n = len(runs[best])
    parts = [f"## Commands ({n} clips: {len({r['id'].split('/')[1] for r in runs[best]})} recordings of "
             f"{len({r['sentence'] for r in runs[best]})} sentences, 9 conditions)\n"]
    rows = []
    for c in order:
        r = runs[c]
        low, high = interval(r)
        clean = [x for x in r if x["condition"] == "clean"]
        delta = "—" if c == best else "{:+.1f} to {:+.1f}".format(*interval(r, runs[best]))
        rows.append([c, f"{wer(r):.1f}%", f"{low:.1f}–{high:.1f}", delta, f"{wer(clean):.1f}%", f"{exact(r):.0f}%",
                     f"{exact(clean):.0f}%", f"{wer(r, 'edits_no_accent'):.1f}%", f"{wer(r, 'char_edits', 'chars'):.1f}%"])
    parts.append(table(["candidate", "WER", "95% interval", f"difference to {best}", "WER clean", "exact", "exact clean",
                        "WER without accents", "CER"], rows))
    conditions = list(dict.fromkeys(r["condition"] for r in runs[best]))
    parts.append("\n### WER by condition\n")
    parts.append(table(["candidate", *conditions], [
        [c, *(f"{wer([r for r in runs[c] if r['condition'] == k]):.1f}" for k in conditions)] for c in order]))
    kinds = list(dict.fromkeys(r["kind"] for r in runs[best]))
    parts.append("\n### WER by kind of command (pausa: silent pause; preenchida: \"é…\", \"hã…\"; alongada: stretched "
                 "vowel; duas_pausas: two pauses; fluente: no hesitation)\n")
    parts.append(table(["candidate", *kinds], [
        [c, *(f"{wer([r for r in runs[c] if r['kind'] == k]):.1f}" for k in kinds)] for c in order]))

    quiet = load("silence")
    parts.append(f"\n## No speech ({len(next(iter(quiet.values())))} noise clips of 1–3 s; any text is invented)\n")
    parts.append(table(["candidate", "clips with text", "words invented"], [
        [c, str(sum(r["hyp_words"] > 0 for r in quiet[c])), str(sum(r["hyp_words"] for r in quiet[c]))]
        for c in order if c in quiet]))

    public = {s: load(s) for s in ("common_voice", "mls") if (DATA / f"{s}.jsonl").exists()}
    if public:
        parts.append("\n## Public sets (sanity only: some candidates trained on them)\n")
        parts.append(table(["candidate", *(f"{s} WER ({len(next(iter(p.values())))})" for s, p in public.items())], [
            [c, *(f"{wer(p[c]):.1f}%" if c in p else "—" for p in public.values())] for c in order]))

    if (OUT / "latency.json").exists():
        latency = json.loads((OUT / "latency.json").read_text(encoding="utf-8"))
        number = lambda x, k: f"{x[k]:.0f}" if x.get(k) else "—"  # noqa: E731
        parts.append("\n## Speed and memory (one model at a time, nothing else running from the bench)\n\n"
                     "\"new length\": first run on a clip of that length. \"after a pause\": 8 s of rest before each command, "
                     "one run.\nVRAM is what the GPU used above the desktop, at the peak.\n")
        parts.append(table(["candidate", "threads", "median ms", "p90 ms", "max ms", "new length ms", "after a pause ms",
                            "15 s clip ms", "load ms", "CPU s per audio s", "peak RAM MB", "VRAM MB"], [
            [x["candidate"], str(x["threads"]), *(number(x, k) for k in (
                "median_ms", "p90_ms", "max_ms", "new_ms", "paused_ms", "long_ms", "load_ms")),
             f"{x['cpu_per_s']:.2f}", number(x, "peak_mb"), number(x, "vram_mb")] for x in latency]))

    if (OUT / "llm.json").exists():
        rows = json.loads((OUT / "llm.json").read_text(encoding="utf-8"))
        parts.append(f"\n## Next to the LLM ({rows[0]['llm']} in Ollama, on the same GPU)\n")
        parts.append(table(["candidate", "STT ms, LLM idle", "STT ms, LLM writing", "LLM tokens/s alone",
                            "LLM tokens/s while transcribing", "LLM kept on the GPU"], [
            [x["candidate"], f"{x['idle_ms']:.0f}", f"{x['busy_ms']:.0f}", f"{x['llm_alone_tps']:.0f}",
             f"{x['llm_with_stt_tps']:.0f}", f"{x['llm_on_gpu']:.0f}%"] for x in rows]))
    return "\n".join(parts) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--errors", metavar="CANDIDATE")
    args = parser.parse_args()
    if args.errors:
        for r in load("commands")[args.errors]:
            if not r["exact"]:
                print(f"{r['id']:<20} {r['best_ref']}  =>  {r['hyp']}")
        return
    text = report()
    (ROOT / "RESULTS.md").write_text("# Results\n\nWritten by `score.py`; how it was measured is in README.md.\n\n" + text,
                                     encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
