"""The same cases through Ollama, with the same file of the model, to compare with llama-server -> out/ollama-N/

Usage: uv run python run_ollama.py [--think] [--round N] candidate=model-in-ollama ...
The models must already be in Ollama (`ollama create`, from the file that download.py brought). It is never closed here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import psutil

from candidates import CANDIDATES
from luna import TOOLS, hear, messages
from run import answer, asked, seed
from score import OUT, cases, summary
from serve import GIB, chat, gpu_used

PORT = 11434


def run(name: str, model: str, options: argparse.Namespace) -> None:
    folder, known = OUT / f"ollama-{'think' if options.think else 'full'}-{options.round}", cases()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "asked.txt").write_text(asked(known))
    file = folder / f"{name}.jsonl"
    done = {json.loads(line)["id"] for line in file.read_text(encoding="utf-8").splitlines()} if file.exists() else set()
    left = [c for i, c in known.items() if i not in done]
    if not left:
        return print(f"{name}: already done", flush=True)
    reasons = CANDIDATES[name].thinks or options.think
    body = {"model": model, "tools": TOOLS, "temperature": 0.2, "top_p": 0.95,
            "max_tokens": 3000 if reasons else 400, "reasoning_effort": "medium" if reasons else "none"}
    before, start = gpu_used(), time.monotonic()
    warm = chat(body | {"messages": messages({}, hear([{"final": True, "text": "Oi.", "confidence": 1}])), "max_tokens": 8}, 900, PORT)
    if warm.get("error"):
        return print(f"{name}: {warm['error']}", flush=True)
    meta = {"model": model, "load_s": round(time.monotonic() - start, 1), "gpu_gib": round(gpu_used() - before, 2)}
    start = time.monotonic()
    with file.open("a", encoding="utf-8", newline="\n") as f:
        for case in left:
            body["seed"] = seed(options.round, case["id"])
            f.write(json.dumps(answer(case, lambda talk: chat(body | {"messages": talk}, 600, PORT)), ensure_ascii=False) + "\n")
            f.flush()
    meta |= {"cases_s": round(time.monotonic() - start, 1), "free_ram_gib": round(psutil.virtual_memory().available / GIB, 2)}
    file.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    s = summary([json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()], known)
    print(f"{name}: {s['ok']:.1f}% of {s['cases']}, {s['undue']} undue, {s['errors']} errors, median {s['median_s']:.2f} s, "
          f"p95 {s['p95_s']:.2f} s, {meta['gpu_gib']} GiB on the GPU", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("pairs", nargs="+")
    options = parser.parse_args()
    for pair in options.pairs:
        name, _, model = pair.partition("=")
        if name not in CANDIDATES or not model:
            raise SystemExit(f"candidate=model-in-ollama, not {pair}")
        run(name, model, options)


if __name__ == "__main__":
    main()
