"""Mede RAM, CPU e trocas de contexto do motor_rs ao vivo.

    ..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I medir.py SEGUNDOS SAIDA.json -- motor_rs.exe --microfone 0

Inicia o comando, amostra a cada 5 s (psutil) e no fim grava um resumo em SAIDA.json.
RAM: working set (o "Memória" do Gerenciador de Tarefas mostra o conjunto privado, que também sai
aqui como "privada"). CPU: tempo de CPU / tempo de parede, em % de UM núcleo.
"""
import json
import subprocess
import sys
import time

import psutil

INTERVALO = 5.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    segundos, saida = float(sys.argv[1]), sys.argv[2]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    p = psutil.Process(proc.pid)
    time.sleep(INTERVALO)  # carregar modelo e abrir o microfone
    t0 = time.perf_counter()
    c0 = p.cpu_times()
    # psutil soma só as threads vivas: se uma thread some, a soma cai; acumula só deltas positivos
    x_ant, ctx = sum(p.num_ctx_switches()), 0
    amostras = []
    while time.perf_counter() - t0 < segundos:
        time.sleep(INTERVALO)
        if proc.poll() is not None:
            break
        m = p.memory_info()
        c = p.cpu_times()
        x = sum(p.num_ctx_switches())
        ctx += max(0, x - x_ant)
        x_ant = x
        amostras.append({
            "t": round(time.perf_counter() - t0, 1),
            "ws_mb": m.rss / 2**20,
            "privada_mb": m.private / 2**20,
            "cpu_s": (c.user + c.system) - (c0.user + c0.system),
            "ctx": ctx,
            "threads": p.num_threads(),
        })
    parede = time.perf_counter() - t0
    vivo = proc.poll() is None
    if vivo:
        proc.terminate()
    log = proc.communicate(timeout=10)[0].decode("utf-8", "replace")
    if not amostras:
        raise SystemExit(f"processo terminou cedo:\n{log}")
    u = amostras[-1]
    resumo = {
        "comando": cmd,
        "duracao_s": round(parede, 1),
        "vivo_no_fim": vivo,
        "ws_mb_medio": round(sum(a["ws_mb"] for a in amostras) / len(amostras), 1),
        "ws_mb_max": round(max(a["ws_mb"] for a in amostras), 1),
        "privada_mb_media": round(sum(a["privada_mb"] for a in amostras) / len(amostras), 1),
        "privada_mb_max": round(max(a["privada_mb"] for a in amostras), 1),
        "cpu_pct_um_nucleo": round(100 * u["cpu_s"] / u["t"], 3),
        "cpu_pct_maquina": round(100 * u["cpu_s"] / u["t"] / psutil.cpu_count(), 4),
        "trocas_contexto_por_s": round(u["ctx"] / u["t"], 1),
        "threads": u["threads"],
        "deteccoes": sum("detecção nota=" in l for l in log.splitlines()),
        "solucos_avisos": sum("soluço no áudio" in l for l in log.splitlines()),
        "log": [l for l in log.splitlines() if "nota máx. 10 s" not in l] + log.splitlines()[-3:],
        "amostras": amostras,
    }
    with open(saida, "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=1)
    print({k: v for k, v in resumo.items() if k not in ("amostras", "log")})
    print("\n".join(resumo["log"]))


if __name__ == "__main__":
    main()
