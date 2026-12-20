"""Alimenta um processo do protocolo do trabalhador.py em tempo real e mede RAM/CPU.
uso: python lado_a_lado.py SEGUNDOS ARQ.raw -- comando..."""
import subprocess
import sys
import threading
import time

import psutil

seg, raw = float(sys.argv[1]), sys.argv[2]
sys.stdout.reconfigure(encoding="utf-8")
cmd = sys.argv[sys.argv.index("--") + 1:]
audio = open(raw, "rb").read()
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
p = psutil.Process(proc.pid)
linhas = []
threading.Thread(target=lambda: linhas.extend(proc.stdout), daemon=True).start()
while not linhas:
    time.sleep(0.05)
t_pronto = time.perf_counter()
arv = [p] + p.children(recursive=True)
def cpu_total():
    return sum(q.cpu_times().user + q.cpu_times().system for q in arv)
c0 = cpu_total()
passo = 16000 * 2 // 10  # 100 ms
pos = 0
ws = []
while time.perf_counter() - t_pronto < seg:
    alvo = t_pronto + (pos // passo + 1) * 0.1
    proc.stdin.write(audio[pos % len(audio):][:passo]); proc.stdin.flush()
    pos += passo
    time.sleep(max(0, alvo - time.perf_counter()))
    if pos % (passo * 50) == 0:
        ms = [q.memory_info() for q in arv]; ws.append((sum(m.rss for m in ms) / 2**20, sum(m.private for m in ms) / 2**20)); nthr = sum(q.num_threads() for q in arv)
cpu = cpu_total() - c0
proc.stdin.close(); proc.wait(timeout=10)
print(f"ws médio {sum(w for w, _ in ws)/len(ws):.1f} MB (máx {max(w for w, _ in ws):.1f}); "
      f"privada média {sum(q for _, q in ws)/len(ws):.1f} MB; CPU {100*cpu/seg:.2f}% de um núcleo; "
      f"threads {nthr}; dets {sum(b'det' in l for l in linhas)}")
