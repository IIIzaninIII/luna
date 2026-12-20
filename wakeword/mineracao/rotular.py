r"""Fase C: ouvir e marcar os trechos guardados pela mineração do motor_rs (--minerar).

Rodar (no PowerShell, na pasta acionador\mineracao):
    ..\..\openwakeword\.venv\Scripts\python.exe -I -X utf8 rotular.py            (marca os que faltam)
    ..\..\openwakeword\.venv\Scripts\python.exe -I -X utf8 rotular.py --resumo   (só o resumo)
Opções: --pasta P (padrão: coleta, ao lado deste arquivo), --todos (também os que não dispararam;
por padrão só os disparos, que são os que importam para o alarme falso).

Para cada trecho (3 s antes e 1 s depois da nota alta) toca o áudio e pergunta:
  c = certo (você disse "ei luna")   f = falso (não disse)   r = repetir   p = pular   s = sair
As respostas vão para rotulos.jsonl (dá para parar e continuar depois). O áudio fica só no disco.
"""
import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent


def opcao(nome, padrao=None):
    return sys.argv[sys.argv.index(nome) + 1] if nome in sys.argv else padrao


def ler_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def resumo(pasta):
    linhas = ler_jsonl(pasta / "eventos.jsonl")
    rot = {r["arquivo"]: r["rotulo"] for r in ler_jsonl(pasta / "rotulos.jsonl")}
    audio = defaultdict(float)  # por sessão do motor: maior tempo de áudio visto
    limiares = sorted({l["limiar"] for l in linhas if l.get("inicio")})
    for l in linhas:
        if "sessao" in l:
            audio[l["sessao"]] = max(audio[l["sessao"]], l["audio_s"])
    horas = sum(audio.values()) / 3600
    ev = [l for l in linhas if "arquivo" in l]
    disp = [e for e in ev if e["disparou"]]
    print(f"\nÁudio ouvido: {horas:.2f} h em {len(audio)} sessão(ões) do motor; limiar(es) {limiares}")
    print(f"Trechos guardados: {len(ev)} (disparos: {len(disp)})")
    for nome, grupo in (("disparos", disp), ("abaixo do limiar", [e for e in ev if not e["disparou"]])):
        c = sum(rot.get(e["arquivo"]) == "certo" for e in grupo)
        f = sum(rot.get(e["arquivo"]) == "falso" for e in grupo)
        sem = sum(e["arquivo"] not in rot or rot[e["arquivo"]] == "pular" for e in grupo)
        print(f"  {nome:<17} certos {c:>4}  falsos {f:>4}  sem marca {sem:>4}")
    f_disp = sum(rot.get(e["arquivo"]) == "falso" for e in disp)
    if horas > 0:
        print(f"Alarmes falsos marcados: {f_disp} em {horas:.2f} h = {f_disp / horas:.2f} por hora")
    # alarme falso por limiar, usando a nota máxima de todos os trechos marcados como falsos
    falsos = sorted((e["nota_max"] for e in ev if rot.get(e["arquivo"]) == "falso"), reverse=True)
    if falsos and horas > 0:
        print("Se o limiar fosse:", "  ".join(f"{l}: {sum(n >= l for n in falsos) / horas:.2f}/h"
                                          for l in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6)))


def tocar(arquivo):
    import sounddevice as sd
    with wave.open(str(arquivo), "rb") as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        taxa = w.getframerate()
    sd.play(a, taxa)
    sd.wait()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pasta = Path(opcao("--pasta", AQUI / "coleta"))
    if not (pasta / "eventos.jsonl").exists():
        print(f"Nada minerado ainda em {pasta}.")
        return
    if "--resumo" in sys.argv:
        resumo(pasta)
        return
    feitos = {r["arquivo"] for r in ler_jsonl(pasta / "rotulos.jsonl") if r["rotulo"] != "pular"}
    ev = [l for l in ler_jsonl(pasta / "eventos.jsonl") if "arquivo" in l and l["arquivo"] not in feitos]
    if "--todos" not in sys.argv:
        ev = [e for e in ev if e["disparou"]]
    ev.sort(key=lambda e: (not e["disparou"], -e["nota_max"]))
    print(f"{len(ev)} trecho(s) para marcar. c = certo, f = falso, r = repetir, p = pular, s = sair")
    with (pasta / "rotulos.jsonl").open("a", encoding="utf-8") as saida:
        for i, e in enumerate(ev, 1):
            print(f"\n[{i}/{len(ev)}] {e['hora']}  nota {e['nota_max']:.2f}{'  (disparou)' if e['disparou'] else ''}")
            while True:
                tocar(pasta / e["arquivo"])
                r = input("   c / f / r / p / s ? ").strip().lower()[:1]
                if r != "r":
                    break
            if r == "s":
                break
            rotulo = {"c": "certo", "f": "falso"}.get(r, "pular")
            saida.write(json.dumps({"arquivo": e["arquivo"], "rotulo": rotulo, "nota_max": e["nota_max"]},
                                   ensure_ascii=False) + "\n")
            saida.flush()
    resumo(pasta)


if __name__ == "__main__":
    main()
