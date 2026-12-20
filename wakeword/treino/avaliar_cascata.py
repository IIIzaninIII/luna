"""Fase F: mede o micro sozinho e a cascata micro → r2 com o próprio motor_rs (modo --wav), nas
mesmas baterias do r2: T3 (16,4 h de MLS pt, alarmes falsos/h), T4 (perto, TV, baixo, confusas) e as
gravações reais reservadas (coleta/cortes/teste).

uso (qualquer python com numpy, ex. o do livekit-wakeword):
  python -I -X utf8 avaliar_cascata.py nome=OPÇÕES [nome=OPÇÕES ...]
  ex.: r2=  micro="--modelo ..\\modelos\\ei_luna_r2_micro_audio.onnx"
       c10="--micro ..\\modelos\\ei_luna_r2_micro_audio.onnx --suspeita 0.1"
Opções são as do motor_rs (caminhos relativos a esta pasta). Grava ei_luna_r2_micro/avaliacao.json.
As reservadas vão num WAV só (3 s de silêncio entre clipes; nota = máxima dentro do clipe).
"""
import json
import re
import shlex
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent.parent
EXE = AQUI.parent / "motor_rs" / "target" / "release" / "motor_rs.exe"
T3 = BASE / "fontes" / "testes" / "dados" / "t3" / "wav"
T4 = BASE / "fontes" / "testes" / "dados" / "t4_ei_luna"
TESTE = AQUI.parent / "coleta" / "cortes" / "teste"
SAIDA = AQUI / "ei_luna_r2_micro"
TMP = Path(tempfile.gettempdir()) / "avaliar_cascata"
LIMIARES = (0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6)
GAP = 3 * 16000


def rodar(opcoes, wav):
    """Notas por quadro de 80 ms, ms/s e o uso do standard (se cascata)."""
    TMP.mkdir(exist_ok=True)
    js = TMP / f"{abs(hash((tuple(opcoes), str(wav))))}.json"
    r = subprocess.run([str(EXE), "--wav", str(wav), "--json", str(js), *opcoes],
                       capture_output=True, text=True, encoding="utf-8", cwd=AQUI)
    if r.returncode:
        raise RuntimeError(r.stderr or r.stdout)
    res = json.loads(js.read_text(encoding="utf-8"))["resultados"][0]
    js.unlink()
    m = re.search(r"acordado ([\d.]+)% do tempo, (\d+) desp", r.stdout)
    return (np.array(res["notas"], np.float32), res["ms_por_s"],
            (float(m.group(1)), int(m.group(2))) if m else None)


def deteccoes(notas, limiar):
    out, ultimo = [], -1e9
    for k, n in enumerate(notas):
        t = (k + 1) * 0.08
        if n >= limiar and t - ultimo >= 2.0:
            out.append(t)
            ultimo = t
    return out


def montar_reservadas():
    itens = json.loads((TESTE / "teste.json").read_text(encoding="utf-8"))
    pedacos, janelas, pos = [np.zeros(GAP, np.int16)], [], GAP
    for it in itens:
        with wave.open(str(TESTE / it["arquivo"]), "rb") as w:
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        janelas.append((pos, pos + len(a)))
        pedacos += [a, np.zeros(GAP, np.int16)]
        pos += len(a) + GAP
    TMP.mkdir(exist_ok=True)
    arq = TMP / "reservadas.wav"
    with wave.open(str(arq), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.concatenate(pedacos).tobytes())
    return arq, itens, janelas


def avaliar(nome, opcoes, reservadas):
    print(f"\n== {nome}: motor_rs {' '.join(opcoes) or '(padrão: r2)'}", flush=True)
    res = {"opcoes": opcoes}
    # T3
    arqs = sorted(T3.glob("*.wav"))
    with ThreadPoolExecutor(8) as ex:
        t3 = list(ex.map(lambda f: rodar(opcoes, f), arqs))
    horas = sum(len(n) for n, _, _ in t3) * 0.08 / 3600
    fa = {l: sum(len(deteccoes(n, l)) for n, _, _ in t3) for l in LIMIARES}
    ms = float(np.mean([m for _, m, _ in t3]))
    uso = [u for _, _, u in t3 if u]
    acordado = float(np.mean([u[0] for u in uso])) if uso else None
    desp_h = sum(u[1] for u in uso) / horas if uso else None
    res["t3"] = {"horas": round(horas, 2), "fa": fa, "fa_h": {l: round(fa[l] / horas, 3) for l in LIMIARES},
                 "ms_por_s": round(ms, 2), "acordado_pct": acordado, "despertares_h": desp_h,
                 "nota_max": round(float(max(n.max() for n, _, _ in t3)), 4)}
    extra = f"; standard acordado {acordado:.2f}% ({desp_h:.0f} despertares/h)" if uso else ""
    print(f"  T3 {horas:.2f} h, {ms:.2f} ms/s{extra}, nota máx. {res['t3']['nota_max']}")
    print("    FA/h " + "  ".join(f"@{l}: {fa[l] / horas:.2f}" for l in LIMIARES))
    # T4
    res["t4"] = {}
    for c in ("perto", "tv", "baixo", "confusas"):
        meta = json.loads((T4 / f"{c}.json").read_text(encoding="utf-8"))
        notas, _, _ = rodar(opcoes, T4 / f"{c}.wav")
        avisos = meta["avisos_s"]
        linha = {}
        for l in LIMIARES:
            d = deteccoes(notas, l)
            ac = [any(a <= t < a + 4.5 for t in d) for a in avisos]
            if c == "confusas":  # a 1ª fala ("ei lua") foi "ei luna" dita sem querer: conta sobre 19
                linha[l] = sum(ac[1:])
            else:
                linha[l] = sum(ac)
        res["t4"][c] = linha
        n = 19 if c == "confusas" else len(avisos)
        print(f"  T4 {c:<8} " + "  ".join(f"@{l}: {linha[l]:>2}/{n}" for l in LIMIARES))
    # reservadas
    arq, itens, janelas = reservadas
    notas, _, _ = rodar(opcoes, arq)
    t = (np.arange(len(notas)) + 1) * 1280
    maximos = [float(notas[(t > a) & (t <= b + 1280)].max()) for a, b in janelas]
    grupos = {"positivas": [], "tv_alta": [], "confusáveis": [], "ambiente": []}
    for it, m in zip(itens, maximos):
        if it["label"] == 1:
            grupos["positivas"].append(m)
            if it["sessao"].startswith("tv_alta"):
                grupos["tv_alta"].append(m)
        elif it["categoria"] == "adversarial":
            grupos["confusáveis"].append(m)
        else:
            grupos["ambiente"].append(m)
    res["reservadas"] = {}
    for g, v in grupos.items():
        v = np.array(v)
        res["reservadas"][g] = {"n": len(v), **{l: int((v >= l).sum()) for l in LIMIARES}}
        print(f"  {g:<11} n={len(v):<4}" + "  ".join(f"@{l}: {int((v >= l).sum()):>3}" for l in LIMIARES))
    res["reservadas"]["notas"] = {it["arquivo"]: round(m, 4) for it, m in zip(itens, maximos)}
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pedidos = [a.split("=", 1) for a in sys.argv[1:]]
    reservadas = montar_reservadas()
    SAIDA.mkdir(exist_ok=True)
    arq = SAIDA / "avaliacao.json"
    tudo = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}
    for nome, ops in pedidos:
        tudo[nome] = avaliar(nome, shlex.split(ops, posix=False), reservadas)
        arq.write_text(json.dumps(tudo, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
