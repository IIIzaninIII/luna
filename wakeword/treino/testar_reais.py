"""Testa modelos nas gravações reais reservadas (coleta/cortes/teste, nunca usadas no treino).

uso (intérprete do livekit-wakeword):
  python -I -X utf8 testar_reais.py nome=caminho.onnx [nome=caminho.onnx ...]
Para cada modelo: acertos por sessão (positivas isoladas e frases corridas), confusáveis que disparam
e disparos nos trechos de ambiente, em vários limiares. Usa a nota máxima de cada clipe, com 1 s de
silêncio antes (aquecimento do modelo) e nada depois (frase corrida não ganha pausa de presente).
Grava testar_reais.json ao lado.
"""
import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
from livekit.wakeword import WakeWordModel

AQUI = Path(__file__).resolve().parent
TESTE = AQUI.parent / "coleta" / "cortes" / "teste"
LIMIARES = (0.3, 0.4, 0.5, 0.6)
BLOCO = 1280


def nota_max(modelo, audio):
    x = np.concatenate([np.zeros(16000, np.int16), audio])
    x = np.pad(x, (0, -len(x) % BLOCO))
    modelo.reset() if hasattr(modelo, "reset") else None
    return max(max(modelo.predict(x[i:i + BLOCO]).values()) for i in range(0, len(x), BLOCO))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modelos = dict(a.split("=", 1) for a in sys.argv[1:])
    itens = json.loads((TESTE / "teste.json").read_text(encoding="utf-8"))
    tudo = {}
    for nome, caminho in modelos.items():
        notas = []
        for it in itens:
            with wave.open(str(TESTE / it["arquivo"]), "rb") as w:
                audio = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            m = WakeWordModel(models=[caminho])  # novo a cada clipe: sem estado de um clipe no outro
            notas.append(nota_max(m, audio))
        grupos = defaultdict(list)
        for it, n in zip(itens, notas):
            if it["label"] == 1:
                grupos[("corrida" if it.get("corrida") else it["sessao"])].append(n)
            elif it["categoria"] == "adversarial":
                grupos["confusáveis"].append(n)
            else:
                grupos["ambiente (4 s cada)"].append(n)
        res = {}
        print(f"\n== {nome}  ({caminho})")
        for g in sorted(grupos, key=lambda k: (k.startswith(("confus", "ambiente")), k)):
            v = np.array(grupos[g])
            res[g] = {"n": len(v), **{str(l): int((v >= l).sum()) for l in LIMIARES}}
            print(f"  {g:<22} n={len(v):<4}" + "".join(f"  @{l}: {int((v >= l).sum()):>3}" for l in LIMIARES))
        pos = np.array([n for it, n in zip(itens, notas) if it["label"] == 1])
        res["TODAS AS POSITIVAS"] = {"n": len(pos), **{str(l): int((pos >= l).sum()) for l in LIMIARES}}
        print(f"  {'TODAS AS POSITIVAS':<22} n={len(pos):<4}"
              + "".join(f"  @{l}: {(pos >= l).mean():>4.0%}" for l in LIMIARES))
        conf = sorted(((n, it["texto"]) for it, n in zip(itens, notas) if it["categoria"] == "adversarial"),
                      reverse=True)
        print("  confusáveis com nota mais alta:", ", ".join(f"{t} {n:.2f}" for n, t in conf[:6]))
        res["notas"] = {it["arquivo"]: round(float(n), 4) for it, n in zip(itens, notas)}
        tudo[nome] = res
    (AQUI / "testar_reais.json").write_text(json.dumps(tudo, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
