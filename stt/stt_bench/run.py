"""Runs the candidates.

  uv run python run.py accuracy [candidate ...]   every set, two candidates at a time -> out/accuracy/
  uv run python run.py latency  [candidate ...]   one at a time, clean commands + long clips -> out/latency.json
  uv run python run.py llm      [candidate ...]   next to the LLM in Ollama (LLM below) -> out/llm.json

Without names: every CPU candidate. "gpu" stands for every GPU candidate.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
DATA, OUT, MODELS = ROOT / "data", ROOT / "out", ROOT.parents[1] / "models"
RUNNER = ROOT / "runner/target/release/stt_runner.exe"
ORT = ROOT / ".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
GPU_SITE = ROOT / "gpu_ort/.venv/Lib/site-packages"
LUNA = [str(ROOT.parent.parent / "target/release/luna_stt.exe")]
WHISPER = [str(ROOT / "gpu_whisper/.venv/Scripts/python.exe"), str(ROOT / "gpu_whisper/whisper_runner.py")]

CANDIDATES = {  # name -> (weights, runner options)
    "cohere-nano-clean": ("cohere-nano-int8", ["--engine", "cohere", "--mode", "clean"]),
    "cohere-nano-verbatim": ("cohere-nano-int8", ["--engine", "cohere", "--mode", "verbatim"]),
    "parakeet-v3": ("parakeet-v3-int8", ["--engine", "tdt"]),
    "parakeet-ptbr": ("parakeet-ptbr-int8", ["--engine", "tdt"]),
    "nemotron-3.5": ("nemotron-3.5", ["--engine", "nemotron"]),
    "cohere-2b-cpu": ("cohere-2b-int8", ["--engine", "cohere"]),
    "cohere-2b-gpu": ("cohere-2b-int8", ["--engine", "cohere", "--gpu", "1"]),
    "cohere-nano-gpu": ("cohere-nano-int8", ["--engine", "cohere", "--gpu", "1"]),
    "whisper-turbo-gpu": ("whisper-turbo", []),
    "whisper-large-v3-gpu": ("whisper-large-v3", []),
    "luna-stt": ("cohere-2b-int8", []),  # ../src, with names.txt
    "luna-stt-nano": ("cohere-nano-int8", []),
}
LATENCY_THREADS = (2, 4, 8)
LATENCY_COMMANDS, LATENCY_LONG, LATENCY_REPEAT = 20, 5, 3
PAUSED_COMMANDS, PAUSE_S = 8, 8  # enough for the GPU to lower its clocks, as between real commands
LLM = "qwen2.5:7b-instruct"


def on_gpu(candidate: str) -> bool:
    return candidate.endswith("-gpu")


class Vram:
    """Highest memory in use on the GPU, above what was in use at the start. Windows does not tell it per process."""

    def __enter__(self) -> Vram:
        self.used: list[int] = []
        self.smi = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "200"],
                                    stdout=subprocess.PIPE, text=True)
        threading.Thread(target=lambda: self.used.extend(int(x) for x in self.smi.stdout), daemon=True).start()
        while not self.used:
            if self.smi.poll() is not None:
                raise SystemExit("nvidia-smi does not tell the memory in use on the GPU")
            time.sleep(0.05)
        self.start = self.used[-1]
        return self

    def __exit__(self, *_: object) -> None:
        self.smi.terminate()

    def peak(self) -> int:
        return max(self.used) - self.start


def wav_path(wav: str) -> Path:
    """A clip of the lists: its name in data/ or, in the lists of an older prepare.py, a full path that may be gone."""
    for name in (wav, wav.replace("\\", "/").rpartition("/data/")[2]):
        if (path := DATA / name).is_file():
            return path
    raise SystemExit(f"{wav} is not in data/: run prepare.py again")


def peak_memory(p: psutil.Process) -> int:
    memory = p.memory_info()
    return getattr(memory, "peak_wset", memory.rss)  # only Windows tells the peak


def feed_luna(process: subprocess.Popen, rows: list[dict], out: Path, repeat: int, pause: float) -> None:
    """The clips go one by one into luna_stt --events, and what stt_runner would write goes to `out`. A clip that fails
    ends it, with the "error" in the last line."""

    def hear(row: dict) -> dict:
        time.sleep(pause)
        process.stdin.write(json.dumps({"wav": row["wav"]}) + "\n")
        process.stdin.flush()
        return json.loads(process.stdout.readline() or '{"error": "luna_stt ended early"}')

    with process.stdin, open(out, "w", encoding="utf-8") as file:
        # luna_stt has no warm-up of its own: the first clip goes once more, timed apart
        events = [hear(rows[0])] if rows else []
        print(json.dumps({"load_ms": None, "first_ms": events[0].get("stt_ms") if events else None}), file=file)
        for row in rows:
            events = [hear(row) for _ in range(repeat)]
            if failed := next((e["error"] for e in events if "error" in e), None):
                print(json.dumps({"id": row["id"], "error": failed}), file=file)
                return
            with wave.open(row["wav"]) as w:
                audio_s = w.getnframes() / w.getframerate()
            times = [e["stt_ms"] for e in events]
            print(json.dumps({"id": row["id"], "text": events[-1]["text"], "ms": float(np.median(times)), "ms_new": times[0],
                              "audio_s": audio_s, "confidence": events[-1]["confidence"], "names": events[-1].get("names", [])},
                             ensure_ascii=False), file=file)


def run(candidate: str, list_: Path, out: Path, *options: str) -> dict:
    """Runs one list; returns the load line plus the CPU time and peak memory of the process."""
    weights, engine = CANDIDATES[candidate]
    out.parent.mkdir(parents=True, exist_ok=True)
    part, full = out.with_suffix(".part"), out.with_suffix(".list")  # full: the list with the whole paths
    rows = [{**r, "wav": str(wav_path(r["wav"]))} for r in map(json.loads, open(list_, encoding="utf-8"))]
    full.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    command, env = [str(RUNNER), "--ort", str(ORT)], None
    if candidate.startswith("whisper"):
        command = WHISPER
    elif on_gpu(candidate):
        command = [str(RUNNER), "--ort", str(GPU_SITE / "onnxruntime/capi/onnxruntime.dll")]
        folders = [str(p) for p in (GPU_SITE / "nvidia").glob("*/bin/**/") if any(p.glob("*.dll"))]
        env = {**os.environ, "PATH": os.pathsep.join([*folders, os.environ["PATH"]])}
    feeder = None
    if candidate.startswith("luna-stt"):
        given = dict(zip(options[::2], options[1::2]))
        repeat, pause = int(given.pop("--repeat", 1)), float(given.pop("--pause", 0))
        process = subprocess.Popen([*LUNA, "--events", "--model", str(MODELS / weights), "--ort", str(ORT),
                                    "--names", str(ROOT / "names.txt"), *(x for pair in given.items() for x in pair)],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8")
        feeder = threading.Thread(target=feed_luna, args=(process, rows, part, repeat, pause))
        feeder.start()
    else:
        process = subprocess.Popen([*command, *engine, "--model", str(MODELS / weights), "--list", str(full),
                                    "--out", str(part), *options], env=env)
    watched, cpu, peak = psutil.Process(process.pid), 0.0, 0
    while process.poll() is None:
        try:
            tree = [watched, *watched.children(recursive=True)]  # a venv's python.exe only starts the real one
            times = [p.cpu_times() for p in tree]
            cpu, peak = sum(t.user + t.system for t in times), max(peak_memory(p) for p in tree)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.05)
    if process.wait() != 0:
        raise SystemExit(f"{candidate}: runner failed on {list_.name}")
    if feeder:
        feeder.join()
        done = [json.loads(line) for line in part.read_text(encoding="utf-8").splitlines()]
        if "error" in done[-1]:
            raise SystemExit(f"{candidate}, {done[-1]['id']} of {list_.name}: {done[-1]['error']}")
        if len(done) != len(rows) + 1:
            raise SystemExit(f"{candidate}: stopped before the end of {list_.name}")
    part.replace(out)
    full.unlink()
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
        list(pool.map(everything, [n for n in names if not on_gpu(n)]))
    for name in filter(on_gpu, names):
        everything(name)


def clips(file: str, count: int, step: bool = False) -> list[dict]:
    rows = [r for r in map(json.loads, open(DATA / file, encoding="utf-8")) if r.get("condition") in (None, "clean", "mls")]
    if not rows:
        raise SystemExit(f"no clean clips in {file}: run prepare.py again")
    return rows[:: max(len(rows) // count, 1)][:count] if step else rows[:count]


def write_list(name: str, rows: list[dict]) -> Path:
    path = OUT / f"{name}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def rows_of(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()[1:]]


def latency(names: list[str]) -> None:
    commands, long = clips("commands.jsonl", LATENCY_COMMANDS, step=True), clips("mls.jsonl", LATENCY_LONG)
    list_, paused = write_list("latency_list", commands + long), write_list("paused_list", commands[:PAUSED_COMMANDS])
    file = OUT / "latency.json"
    results = {(r["candidate"], r["threads"]): r for r in (json.loads(file.read_text()) if file.exists() else [])}
    for name in names:
        for threads in (4,) if on_gpu(name) else LATENCY_THREADS:
            out = OUT / "latency" / f"{name}.{threads}.jsonl"
            with Vram() if on_gpu(name) else nullcontext() as vram:
                info = run(name, list_, out, "--threads", str(threads), "--repeat", str(LATENCY_REPEAT))
                vram_mb = vram.peak() if vram else 0
            rows = rows_of(out)
            short = [r["ms"] for r in rows[: len(commands)]]
            result = results[name, threads] = {
                "candidate": name, "threads": threads, "median_ms": float(np.median(short)),
                "p90_ms": float(np.percentile(short, 90)), "max_ms": max(short),
                "new_ms": float(np.median([r["ms_new"] for r in rows[: len(commands)]])),
                "long_ms": float(np.median([r["ms"] for r in rows[len(commands):]])),
                "load_ms": info["load_ms"], "first_ms": info["first_ms"], "peak_mb": info["peak_mb"], "vram_mb": vram_mb,
                "cpu_per_s": info["cpu_s"] / (LATENCY_REPEAT * sum(r["audio_s"] for r in rows)),
            }
            if threads == 4:
                out = OUT / "latency" / f"{name}.paused.jsonl"
                run(name, paused, out, "--threads", "4", "--pause", str(PAUSE_S))
                result["paused_ms"] = float(np.median([r["ms"] for r in rows_of(out)]))
            print(f"{name}, {threads} threads: {result['median_ms']:.0f} ms", flush=True)
            file.write_text(json.dumps(list(results.values()), indent=1), encoding="utf-8")


def ollama(path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:11434/api/{path}", data), timeout=300) as r:
        return json.load(r)


def generate(tokens: int, keep_alive: str = "10m") -> float:
    """Tokens per second of the LLM, in a fixed-size answer."""
    r = ollama("generate", {"model": LLM, "prompt": "Conte uma história longa sobre o mar.", "stream": False,
                            "keep_alive": keep_alive, "options": {"num_predict": tokens, "temperature": 0, "seed": 1}})
    return r["eval_count"] / (r["eval_duration"] / 1e9)


def llm_on_gpu() -> float:
    m = next(m for m in ollama("ps")["models"] if m["name"] == LLM)
    return 100 * m["size_vram"] / m["size"]


def llm(names: list[str]) -> None:
    """STT latency with the LLM loaded and idle, then while it writes; and what the LLM loses with the STT loaded."""
    list_ = write_list("llm_list", clips("commands.jsonl", LATENCY_COMMANDS, step=True))
    file = OUT / "llm.json"
    results = {r["candidate"]: r for r in (json.loads(file.read_text()) if file.exists() else [])}
    generate(16)
    alone = generate(200)
    try:
        for name in names:
            out = OUT / "llm" / f"{name}.idle.jsonl"
            run(name, list_, out, "--repeat", str(LATENCY_REPEAT))
            idle = float(np.median([r["ms"] for r in rows_of(out)]))
            out, stop, speeds = OUT / "llm" / f"{name}.busy.jsonl", threading.Event(), []

            def write() -> None:
                while not stop.is_set():
                    speeds.append(generate(100))

            writer = threading.Thread(target=write)
            writer.start()
            try:
                run(name, list_, out, "--repeat", str(LATENCY_REPEAT))
            finally:
                stop.set()
                writer.join()
            results[name] = {"candidate": name, "llm": LLM, "idle_ms": idle,
                             "busy_ms": float(np.median([r["ms"] for r in rows_of(out)])),
                             "llm_alone_tps": alone, "llm_with_stt_tps": float(np.median(speeds)), "llm_on_gpu": llm_on_gpu()}
            print(results[name], flush=True)
            file.write_text(json.dumps(list(results.values()), indent=1), encoding="utf-8")
    finally:
        ollama("generate", {"model": LLM, "keep_alive": 0})  # leaves the GPU as it was


def main() -> None:
    actions = {"accuracy": accuracy, "latency": latency, "llm": llm}
    if len(sys.argv) < 2 or sys.argv[1] not in actions:
        sys.exit(__doc__)
    names = sys.argv[2:] or [n for n in CANDIDATES if not on_gpu(n)]
    if names == ["gpu"]:
        names = [n for n in CANDIDATES if on_gpu(n)]
    if unknown := [n for n in names if n not in CANDIDATES]:
        sys.exit(f"unknown candidate: {', '.join(unknown)} (known: {', '.join(CANDIDATES)})")
    actions[sys.argv[1]](names)


if __name__ == "__main__":
    main()
