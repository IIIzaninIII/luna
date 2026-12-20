"""Feeds a process that speaks the comparison harness's worker protocol in real time and measures RAM/CPU.
usage: python side_by_side.py SECONDS FILE.raw -- command..."""
import subprocess
import sys
import threading
import time

import psutil

sec, raw = float(sys.argv[1]), sys.argv[2]
sys.stdout.reconfigure(encoding="utf-8")
cmd = sys.argv[sys.argv.index("--") + 1:]
audio = open(raw, "rb").read()
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
p = psutil.Process(proc.pid)
lines = []
threading.Thread(target=lambda: lines.extend(proc.stdout), daemon=True).start()
while not lines:
    time.sleep(0.05)
t_ready = time.perf_counter()
tree = [p] + p.children(recursive=True)
def cpu_total():
    return sum(q.cpu_times().user + q.cpu_times().system for q in tree)
c0 = cpu_total()
step = 16000 * 2 // 10  # 100 ms
pos = 0
ws = []
while time.perf_counter() - t_ready < sec:
    target = t_ready + (pos // step + 1) * 0.1
    proc.stdin.write(audio[pos % len(audio):][:step]); proc.stdin.flush()
    pos += step
    time.sleep(max(0, target - time.perf_counter()))
    if pos % (step * 50) == 0:
        ms = [q.memory_info() for q in tree]; ws.append((sum(m.rss for m in ms) / 2**20, sum(m.private for m in ms) / 2**20)); nthr = sum(q.num_threads() for q in tree)
cpu = cpu_total() - c0
proc.stdin.close(); proc.wait(timeout=10)
print(f"mean ws {sum(w for w, _ in ws)/len(ws):.1f} MB (max {max(w for w, _ in ws):.1f}); "
      f"mean private {sum(q for _, q in ws)/len(ws):.1f} MB; CPU {100*cpu/sec:.2f}% of one core; "
      f"threads {nthr}; dets {sum(b'det' in l for l in lines)}")
