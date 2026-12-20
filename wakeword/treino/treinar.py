"""Treina um "ei luna" próprio: receita da v2_tts + as gravações reais do usuário.

uso (intérprete do livekit-wakeword):
  ..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 treinar.py [nome] [--passos N] [--so-exportar]
  (--so-exportar: pula o treino e calibra/exporta o checkpoint já salvo em runs/<nome>/standard.pt)

Conjuntos (mesma config da v2: treino/ei_luna_v2/ei_luna_v2.yaml, augmentação, calibração e exportação
do `livekit-wakeword train --type standard`, repetindo `pipeline.run_train`):
- v2 (TTS LiveKit), pela pasta de .npy que sobrou;
- TTS local (acionador/tts_local/saida);
- gravações reais cortadas (acionador/coleta/parquet_reais), gerado por coleta/cortar.py.
Os conjuntos Parquet entram por caminho RELATIVO com "/": com caminho absoluto do Windows, o
`load_clipsets` (wakeword_train/data.py:97) grava o cache .npy por cima da pasta e apaga o Parquet.
Sai modelos/<nome>.onnx (padrão ei_luna_r1) e treino/<nome>/ (checkpoint, log).
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from livekit.wakeword_train.config import load_config
from livekit.wakeword_train.encoders import load_pretrained
from livekit.wakeword_train.export import calibrate, export_streaming
from livekit.wakeword_train.loop import TrainConfig, calibration_logit, default_aug, train
from livekit.wakeword_train.pipeline import STANDARD_P_PARTY

AQUI = Path(__file__).resolve().parent
ACIONADOR = AQUI.parent
BASE = ACIONADOR.parent  # assistente-ouvido
V2 = BASE / "treino" / "ei_luna_v2" / "ei_luna_v2.yaml"
EXTRAS = [ACIONADOR / "tts_local" / "saida", ACIONADOR / "coleta" / "parquet_reais"]


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    nome = args[0] if args else "ei_luna_r1"
    base = load_config(V2)
    passos = int(sys.argv[sys.argv.index("--passos") + 1]) if "--passos" in sys.argv else base.steps

    v2 = base.dataset_dir / "natural"
    assert all((v2 / c / "ends.npy").exists() for c in ("positive", "adversarial", "speech")), v2
    os.chdir(BASE)
    rels = [e.relative_to(BASE).as_posix() for e in EXTRAS]
    for r in rels:
        assert any(Path(r, "data").glob("train-*.parquet")), r
        copia = Path(r + "_copia")  # cópia de segurança, por via das dúvidas
        if not copia.exists():
            shutil.copytree(r, copia)
    dados = [str(v2), *rels]
    saida = AQUI / nome
    cfg = base.model_copy(update={"model_name": nome, "output_dir": saida, "steps": passos})
    print("conjuntos:", *dados, sep="\n  ", flush=True)
    print(f"passos {cfg.steps}, alvo {cfg.target_fpph} FA/h no limiar 0,5", flush=True)

    t0 = time.perf_counter()
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    saida.mkdir(parents=True, exist_ok=True)  # export_streaming não cria a pasta
    start = load_pretrained("standard").bake(cfg.wakeword)
    aug = default_aug(start)
    ultimo = [0.0]

    def progresso(i: int, n: int) -> None:
        if time.perf_counter() - ultimo[0] > 60 or i == n:
            ultimo[0] = time.perf_counter()
            print(f"  passo {i}/{n} ({time.perf_counter() - t0:.0f} s)", flush=True)

    if "--so-exportar" in sys.argv:
        det = start
        det.load_state_dict(torch.load(cfg.runs_dir / "standard.pt", map_location="cpu"))
        det = det.to("cuda" if torch.cuda.is_available() else "cpu")
    else:
        det = train(start, dados, TrainConfig(steps=cfg.steps, aug=replace(aug, p_party=STANDARD_P_PARTY)),
                    progress=progresso)
        torch.save(det.state_dict(), cfg.runs_dir / "standard.pt")
    c = calibration_logit(det, target_fpph=cfg.target_fpph, aug=aug)
    print(f"calibração: nota 0,5 = {cfg.target_fpph} FA/h (logit {c:.2f})", flush=True)
    meta = {"wake_word": cfg.wakeword, "language": cfg.language, "threshold": "0.5",
            "format": "livekit-wakeword-v2"}
    out = export_streaming(calibrate(det.cpu(), c), cfg.model_path("standard"), metadata=meta)
    final = ACIONADOR / "modelos" / f"{nome}.onnx"
    shutil.copy2(out, final)
    print(f"modelo: {final} ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
