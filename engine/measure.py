"""Measures RAM, CPU and context switches of the live engine.

    ..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I measure.py SECONDS OUT.json -- luna_engine.exe --mic 0

Starts the command, samples every 5 s (psutil) and at the end writes a summary to OUT.json.
RAM: working set (Task Manager's "Memory" column shows the private set, which is also reported
here as "private"). CPU: CPU time / wall time, in % of ONE core.
"""
import json
import subprocess
import sys
import tempfile
import time

import psutil

INTERVAL = 5.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    seconds, out = float(sys.argv[1]), sys.argv[2]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    samples = []
    # a file, not a pipe: nobody reads the output while it runs, and a full pipe would stop the engine
    with tempfile.TemporaryFile() as output:
        proc = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT)
        try:
            measure(proc, seconds, samples)
        except psutil.NoSuchProcess:
            pass  # it ended meanwhile: its output says why
        finally:
            alive = proc.poll() is None
            if alive:
                proc.terminate()
            proc.wait(timeout=10)
        output.seek(0)
        log = output.read().decode("utf-8", "replace")
    if not samples:
        raise SystemExit(f"the process ended early:\n{log}")
    write_summary(cmd, alive, log, samples, out)


def measure(proc, seconds, samples):
    """Adds a sample every INTERVAL to `samples`, until the time or the process ends."""
    p = psutil.Process(proc.pid)
    time.sleep(INTERVAL)  # load the model and open the microphone
    t0 = time.perf_counter()
    c0 = p.cpu_times()
    # psutil only sums the live threads: if a thread exits the sum drops; accumulate positive deltas only
    x_prev, ctx = sum(p.num_ctx_switches()), 0
    while time.perf_counter() - t0 < seconds:
        time.sleep(INTERVAL)
        if proc.poll() is not None:
            break
        m = p.memory_info()
        c = p.cpu_times()
        x = sum(p.num_ctx_switches())
        ctx += max(0, x - x_prev)
        x_prev = x
        samples.append({
            "t": round(time.perf_counter() - t0, 1),
            "ws_mb": m.rss / 2**20,
            "private_mb": m.private / 2**20,
            "cpu_s": (c.user + c.system) - (c0.user + c0.system),
            "ctx": ctx,
            "threads": p.num_threads(),
        })


def write_summary(cmd, alive, log, samples, out):
    u = samples[-1]
    summary = {
        "command": cmd,
        "duration_s": u["t"],
        "alive_at_end": alive,
        "ws_mb_mean": round(sum(a["ws_mb"] for a in samples) / len(samples), 1),
        "ws_mb_max": round(max(a["ws_mb"] for a in samples), 1),
        "private_mb_mean": round(sum(a["private_mb"] for a in samples) / len(samples), 1),
        "private_mb_max": round(max(a["private_mb"] for a in samples), 1),
        "cpu_pct_one_core": round(100 * u["cpu_s"] / u["t"], 3),
        "cpu_pct_machine": round(100 * u["cpu_s"] / u["t"] / psutil.cpu_count(), 4),
        "context_switches_per_s": round(u["ctx"] / u["t"], 1),
        "threads": u["threads"],
        "detections": sum("detection score=" in l or l.startswith('{"det": true') for l in log.splitlines()),
        "glitch_warnings": sum("audio glitch" in l for l in log.splitlines()),
        "log": [l for l in log.splitlines() if "max score 10 s" not in l] + log.splitlines()[-3:],
        "samples": samples,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print({k: v for k, v in summary.items() if k not in ("samples", "log")})
    print("\n".join(summary["log"]))


if __name__ == "__main__":
    main()
