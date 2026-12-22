"""Runs the candidates.

  uv run python run.py accuracy [candidate ...]   every set, two candidates at a time -> out/accuracy/
  uv run python run.py latency  [candidate ...]   one at a time, clean commands + long clips -> out/latency.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
DATA, OUT, MODELS = ROOT / "data", ROOT / "out", ROOT / "models"
RUNNER = ROOT / "runner/target/release/stt_runner.exe"
ORT = ROOT / ".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"

CANDIDATES = {  # name -> (weights, runner options)
    "cohere-nano-clean": ("cohere-nano-int8", ["--engine", "cohere", "--mode", "clean"]),
    "cohere-nano-verbatim": ("cohere-nano-int8", ["--engine", "cohere", "--mode", "verbatim"]),
    "parakeet-v3": ("parakeet-v3-int8", ["--engine", "tdt"]),
    "parakeet-ptbr": ("parakeet-ptbr-int8", ["--engine", "tdt"]),
    "nemotron-3.5": ("nemotron-3.5", ["--engine", "nemotron"]),
}
LATENCY_THREADS = (2, 4, 8)
LATENCY_COMMANDS, LATENCY_LONG, LATENCY_REPEAT = 20, 5, 3


def run(candidate: str, list_: Path, out: Path, *options: str) -> dict:
    """Runs one list; returns the load line plus the CPU time and peak memory of the process."""
    weights, engine = CANDIDATES[candidate]
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    process = subprocess.Popen([str(RUNNER), *engine, "--model", str(MODELS / weights), "--list", str(list_),
                                "--out", str(part), "--ort", str(ORT), *options])
    watched, cpu, peak = psutil.Process(process.pid), 0.0, 0
    while process.poll() is None:
        try:
            times = watched.cpu_times()
            cpu, peak = times.user + times.system, watched.memory_info().peak_wset
        except psutil.NoSuchProcess:
            break
        time.sleep(0.05)
    if process.wait() != 0:
        raise SystemExit(f"{candidate}: runner failed on {list_.name}")
    part.replace(out)
    return {**json.loads(out.read_text(encoding="utf-8").splitlines()[0]), "cpu_s": cpu, "peak_mb": peak / 1e6}


def accuracy(names: list[str]) -> None:
    sets = sorted(DATA.glob("*.jsonl"))
    if not sets:
        raise SystemExit("run prepare.py first")

    def everything(name: str) -> None:
        start = time.time()
        for set_ in sets:
            run(name, set_, OUT / "accuracy" / f"{name}.{set_.stem}.jsonl")
        print(f"{name}: {time.time() - start:.0f} s", flush=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(everything, names))


def latency(names: list[str]) -> None:
    commands = [r for r in map(json.loads, open(DATA / "commands.jsonl", encoding="utf-8")) if r["condition"] == "clean"]
    commands = commands[:: len(commands) // LATENCY_COMMANDS][:LATENCY_COMMANDS]
    long = [json.loads(x) for x in open(DATA / "mls.jsonl", encoding="utf-8")][:LATENCY_LONG]
    list_ = OUT / "latency_list.jsonl"
    list_.parent.mkdir(exist_ok=True)
    list_.write_text("".join(json.dumps(r) + "\n" for r in commands + long), encoding="utf-8")
    file = OUT / "latency.json"
    results = {(r["candidate"], r["threads"]): r for r in (json.loads(file.read_text()) if file.exists() else [])}
    for name in names:
        for threads in LATENCY_THREADS:
            out = OUT / "latency" / f"{name}.{threads}.jsonl"
            info = run(name, list_, out, "--threads", str(threads), "--repeat", str(LATENCY_REPEAT))
            rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()[1:]]
            short = [r["ms"] for r in rows[: len(commands)]]
            results[name, threads] = {
                "candidate": name, "threads": threads, "median_ms": float(np.median(short)),
                "p90_ms": float(np.percentile(short, 90)), "max_ms": max(short),
                "long_ms": float(np.median([r["ms"] for r in rows[len(commands):]])),
                "load_ms": info["load_ms"], "first_ms": info["first_ms"], "peak_mb": info["peak_mb"],
                "cpu_per_s": info["cpu_s"] / (LATENCY_REPEAT * sum(r["audio_s"] for r in rows)),
            }
            print(f"{name}, {threads} threads: {results[name, threads]['median_ms']:.0f} ms", flush=True)
            file.write_text(json.dumps(list(results.values()), indent=1), encoding="utf-8")


def main() -> None:
    actions = {"accuracy": accuracy, "latency": latency}
    if len(sys.argv) < 2 or sys.argv[1] not in actions:
        sys.exit(__doc__)
    names = sys.argv[2:] or list(CANDIDATES)
    if unknown := [n for n in names if n not in CANDIDATES]:
        sys.exit(f"unknown candidate: {', '.join(unknown)} (known: {', '.join(CANDIDATES)})")
    actions[sys.argv[1]](names)


if __name__ == "__main__":
    main()
