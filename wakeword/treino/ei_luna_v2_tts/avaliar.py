"""Compara v1, v2 (reduzida) e v2_tts no teste do bench da v1 e no teste de vozes TTS locais novas.

  ..\\..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 avaliar.py
Grava avaliacao.json aqui. Só lê os conjuntos (load_bench, sem o cache que apaga Parquet no Windows).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from livekit_wakeword_bench import benchmark

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[2]
MODELOS = {
    "v1": BASE / "treino" / "ei_luna" / "ei_luna.onnx",
    "v2": BASE / "treino" / "ei_luna_v2" / "ei_luna_v2.onnx",
    "v2_tts": AQUI / "ei_luna_v2_tts.onnx",
}
CONJUNTOS = {
    "teste_v1 (bench LiveKit)": Path.home() / ".cache" / "livekit-wakeword" / "datasets" / "ei_luna" / "test",
    "tts_local_teste (10 vozes novas)": BASE / "acionador" / "tts_local" / "saida_teste",
}
LIMIARES = (0.3, 0.5, 0.7, 0.8, 0.9)


def por_frase(res) -> dict:
    """Recall e disparos por confusável em vários limiares, a partir das notas máximas por clipe."""
    out = {}
    df = res.frame()
    acc = defaultdict(lambda: defaultdict(int))
    for _, r in df.iterrows():
        if r["label"] == 1:
            k = "POSITIVAS"
        elif r["category"] == "adversarial":
            k = str(r["phrase"])
        else:
            continue
        acc[k]["n"] += 1
        for l in LIMIARES:
            acc[k][str(l)] += bool(r["max_score"] >= l)
    for k, d in acc.items():
        out[k] = {"n": d["n"], **{l: round(d[l] / d["n"], 3) for l in map(str, LIMIARES)}}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    tudo = {}
    for cj, d in CONJUNTOS.items():
        for nome, m in MODELOS.items():
            res = benchmark(str(m), d, split="test", workers=4, progress=False)
            s = res.summary()
            s.pop("curve", None)
            a = s["at_threshold"]
            tudo[f"{cj} | {nome}"] = {"resumo": s, "por_frase": por_frase(res)}
            print(f"{cj:<34} {nome:<7} score {s['score']:.3f}  @0,5: recall {a['recall']:.3f}  "
                  f"FA/h {a['fpph']:.2f}  confusáveis aceitas {a['adversarial_false_accept_rate']:.1%}", flush=True)
    (AQUI / "avaliacao.json").write_text(json.dumps(tudo, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
