"""Fase F: treina o modelo micro do "ei luna", destilado de um standard já treinado (padrão: r2).

uso (intérprete do livekit-wakeword):
  ..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 treinar_micro.py [professor] [--passos N] [--so-exportar]

Repete o `pipeline._train_micro` do livekit (BC-ResNet, destilação com peso 2, p_party 0,6, calibração
com temperatura 4), com os MESMOS conjuntos do treinar.py (TTS v2 + TTS local + gravações reais).
O professor é ~/.cache/livekit-wakeword/runs/<professor>/standard.pt. Sai
modelos/<professor>_micro.onnx (entradas `mel` (1, 8, 40) + estados s0..sK, saídas `score` + s<i>_out;
os parâmetros do log-mel vão nos metadados) e o checkpoint em runs/<professor>/micro.pt.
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
from livekit.wakeword_train.export import calibrate
from livekit.wakeword_train.loop import TrainConfig, calibration_logit, default_aug, train
from livekit.wakeword_train.micro import export_micro
from livekit.wakeword_train.pipeline import MICRO_P_PARTY

from treinar import ACIONADOR, AQUI, BASE, EXTRAS, V2


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    professor = args[0] if args else "ei_luna_r2"
    base = load_config(V2)
    passos = int(sys.argv[sys.argv.index("--passos") + 1]) if "--passos" in sys.argv else base.micro_steps

    v2 = base.dataset_dir / "natural"
    os.chdir(BASE)
    rels = [e.relative_to(BASE).as_posix() for e in EXTRAS]
    for r in rels:
        assert any(Path(r, "data").glob("train-*.parquet")), r
    dados = [str(v2), *rels]
    cfg = base.model_copy(update={"model_name": professor, "output_dir": AQUI / f"{professor}_micro"})
    std_ckpt = cfg.runs_dir / "standard.pt"
    assert std_ckpt.exists(), std_ckpt
    saida = AQUI / f"{professor}_micro"
    saida.mkdir(parents=True, exist_ok=True)
    print("professor:", std_ckpt, "\nconjuntos:", *dados, sep="\n  ", flush=True)
    print(f"passos {passos}", flush=True)

    t0 = time.perf_counter()
    start = load_pretrained("micro").bake(cfg.wakeword)
    aug = default_aug(start)
    ultimo = [0.0]

    def progresso(i: int, n: int) -> None:
        if time.perf_counter() - ultimo[0] > 60 or i == n:
            ultimo[0] = time.perf_counter()
            print(f"  passo {i}/{n} ({time.perf_counter() - t0:.0f} s)", flush=True)

    if "--so-exportar" in sys.argv:
        mdet = start
        mdet.load_state_dict(torch.load(cfg.runs_dir / "micro_bruto.pt", map_location="cpu"))
        mdet = mdet.to("cuda" if torch.cuda.is_available() else "cpu")
    else:
        teacher = load_pretrained("standard").bake(cfg.wakeword)
        teacher.load_state_dict(torch.load(std_ckpt, map_location="cpu"))
        tc = TrainConfig(steps=passos, ft_top_blocks=None, kd_weight=2.0, aug=replace(aug, p_party=MICRO_P_PARTY))
        mdet = train(start, dados, tc, teacher=teacher, progress=progresso)
        torch.save(mdet.state_dict(), cfg.runs_dir / "micro_bruto.pt")  # antes da calibração
    c = calibration_logit(mdet, target_fpph=cfg.target_fpph, aug=aug)
    print(f"calibração: nota 0,5 = {cfg.target_fpph} FA/h (logit {c:.2f}, temperatura 4)", flush=True)
    mdet = calibrate(mdet.cpu(), c, temperature=4.0)
    torch.save(mdet.state_dict(), cfg.runs_dir / "micro.pt")
    arquivos = export_micro(mdet, saida, professor, dataset=dados)
    final = ACIONADOR / "modelos" / f"{professor}_micro.onnx"
    shutil.copy2(arquivos["onnx"], final)
    print(f"modelo: {final} ({final.stat().st_size / 1e3:.0f} kB, {time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
