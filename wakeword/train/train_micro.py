"""Phase F: trains the "ei luna" micro model, distilled from an already trained standard model (default: r2).

usage (livekit-wakeword interpreter):
  ..\\..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -X utf8 train_micro.py [teacher] [--steps N] [--export-only]

Repeats livekit's `pipeline._train_micro` (BC-ResNet, distillation weight 2, p_party 0.6, calibration with
temperature 4), with the SAME datasets as train_standard.py (v2 TTS + local TTS + real recordings).
The teacher is ~/.cache/livekit-wakeword/runs/<teacher>/standard.pt. Writes models/<teacher>_micro.onnx
(inputs `mel` (1, 8, 40) + states s0..sK, outputs `score` + s<i>_out; the log-mel parameters go in the
metadata) and the checkpoint in runs/<teacher>/micro.pt.
"""
from __future__ import annotations

import argparse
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

from train_standard import BASE, EXTRAS, HERE, REPO, V2


def read_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="train_micro.py", allow_abbrev=False)
    parser.add_argument("teacher", nargs="?", default="ei_luna_r2")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--export-only", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = read_args(sys.argv[1:])
    teacher_name = args.teacher
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    base = load_config(V2)
    steps = base.micro_steps if args.steps is None else args.steps

    v2 = base.dataset_dir / "natural"
    os.chdir(BASE)
    rels = [e.relative_to(BASE).as_posix() for e in EXTRAS]
    for r in rels:
        assert any(Path(r, "data").glob("train-*.parquet")), r
    data = [str(v2), *rels]
    cfg = base.model_copy(update={"model_name": teacher_name, "output_dir": HERE / f"{teacher_name}_micro"})
    std_ckpt = cfg.runs_dir / "standard.pt"
    assert std_ckpt.exists(), std_ckpt
    out_dir = HERE / f"{teacher_name}_micro"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("teacher:", std_ckpt, "\ndatasets:", *data, sep="\n  ", flush=True)
    print(f"steps {steps}", flush=True)

    t0 = time.perf_counter()
    start = load_pretrained("micro").bake(cfg.wakeword)
    aug = default_aug(start)
    last = [0.0]

    def progress(i: int, n: int) -> None:
        if time.perf_counter() - last[0] > 60 or i == n:
            last[0] = time.perf_counter()
            print(f"  step {i}/{n} ({time.perf_counter() - t0:.0f} s)", flush=True)

    if args.export_only:
        mdet = start
        mdet.load_state_dict(torch.load(cfg.runs_dir / "micro_raw.pt", map_location="cpu"))
        mdet = mdet.to("cuda" if torch.cuda.is_available() else "cpu")
    else:
        teacher = load_pretrained("standard").bake(cfg.wakeword)
        teacher.load_state_dict(torch.load(std_ckpt, map_location="cpu"))
        tc = TrainConfig(steps=steps, ft_top_blocks=None, kd_weight=2.0, aug=replace(aug, p_party=MICRO_P_PARTY))
        mdet = train(start, data, tc, teacher=teacher, progress=progress)
        torch.save(mdet.state_dict(), cfg.runs_dir / "micro_raw.pt")  # before calibration
    c = calibration_logit(mdet, target_fpph=cfg.target_fpph, aug=aug)
    print(f"calibration: score 0.5 = {cfg.target_fpph} FA/h (logit {c:.2f}, temperature 4)", flush=True)
    mdet = calibrate(mdet.cpu(), c, temperature=4.0)
    torch.save(mdet.state_dict(), cfg.runs_dir / "micro.pt")
    files = export_micro(mdet, out_dir, teacher_name, dataset=data)
    final = REPO / "models" / f"{teacher_name}_micro.onnx"
    shutil.copy2(files["onnx"], final)
    print(f"model: {final} ({final.stat().st_size / 1e3:.0f} kB, {time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
