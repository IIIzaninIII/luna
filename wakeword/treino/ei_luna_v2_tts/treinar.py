"""Treina "ei luna" v2 + falas TTS locais (acionador/tts_local/saida) — modelo ei_luna_v2_tts.

Igual ao `livekit-wakeword train --type standard` da v2 (mesma config: treino/ei_luna_v2/ei_luna_v2.yaml,
10 000 passos, mesma augmentação, calibração e exportação), só que a lista de conjuntos recebe também
o Parquet gerado localmente (Kokoro, Piper, XTTS-v2, F5). Não gera fala nova nem usa a cota de TTS.

Rodar com o intérprete do livekit-wakeword:
  ..\\..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 treinar.py
"""
from __future__ import annotations

import logging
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
BASE = AQUI.parents[2]  # assistente-ouvido
V2 = BASE / "treino" / "ei_luna_v2" / "ei_luna_v2.yaml"
TTS_LOCAL = BASE / "acionador" / "tts_local" / "saida"
NOME = "ei_luna_v2_tts"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    base = load_config(V2)
    # Bug do treinador no Windows (data.py, load_clipsets): CACHE / "clipsets" / "C:\\..." vira o próprio
    # caminho absoluto, então o "cache" .npy é gravado POR CIMA da pasta do conjunto e o Parquet some.
    # Foi o que aconteceu com datasets/ei_luna*/natural: só restam os .npy (válidos, mas o pipeline
    # passa a dizer "missing"). Por isso:
    # - a v2 entra direto pela pasta de .npy (o load_clipsets lê o cache e não apaga mais nada);
    # - o conjunto local entra por caminho RELATIVO com "/", que cai em CACHE/clipsets/<nome> como devia.
    v2 = base.dataset_dir / "natural"
    assert all((v2 / c / "ends.npy").exists() for c in ("positive", "adversarial", "speech")), v2
    rel = TTS_LOCAL.relative_to(BASE).as_posix()
    import os
    os.chdir(BASE)
    assert any(Path(rel, "data").glob("train-*.parquet")), rel
    dados = [str(v2), rel]
    cfg = base.model_copy(update={"model_name": NOME, "output_dir": AQUI})
    print("conjuntos:", *dados, sep="\n  ", flush=True)
    print(f"passos {cfg.steps}, alvo {cfg.target_fpph} FA/h no limiar 0,5", flush=True)

    t0 = time.perf_counter()
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    start = load_pretrained("standard").bake(cfg.wakeword)
    aug = default_aug(start)
    ultimo = [0.0]

    def progresso(i: int, n: int) -> None:
        if time.perf_counter() - ultimo[0] > 60 or i == n:
            ultimo[0] = time.perf_counter()
            print(f"  passo {i}/{n} ({time.perf_counter() - t0:.0f} s)", flush=True)

    det = train(start, dados, TrainConfig(steps=cfg.steps, aug=replace(aug, p_party=STANDARD_P_PARTY)),
                progress=progresso)
    torch.save(det.state_dict(), cfg.runs_dir / "standard.pt")
    c = calibration_logit(det, target_fpph=cfg.target_fpph, aug=aug)
    print(f"calibração: nota 0,5 = {cfg.target_fpph} FA/h (logit {c:.2f})", flush=True)
    meta = {"wake_word": cfg.wakeword, "language": cfg.language, "threshold": "0.5",
            "format": "livekit-wakeword-v2"}
    out = export_streaming(calibrate(det.cpu(), c), cfg.model_path("standard"), metadata=meta)
    print(f"modelo: {out} ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
