"""Trains "ei luna" v2 + local TTS speech (tts/output) — the ei_luna_v2_tts model.

Same as the v2 `livekit-wakeword train --type standard` (same config: <project>/treino/ei_luna_v2/ei_luna_v2.yaml,
10,000 steps, same augmentation, calibration and export), except that the dataset list also gets the
locally generated Parquet (Kokoro, Piper, XTTS-v2, F5). Generates no new speech and uses no TTS quota.

Run with the livekit-wakeword interpreter:
  ..\\..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 train_v2.py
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO.parent  # the folder that holds this repository
V2 = BASE / "treino" / "ei_luna_v2" / "ei_luna_v2.yaml"  # config of the v2 run, outside this repository
LOCAL_TTS = REPO / "tts" / "output"
NAME = "ei_luna_v2_tts"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    base = load_config(V2)
    # Trainer bug on Windows (data.py, load_clipsets): CACHE / "clipsets" / "C:\\..." becomes the absolute
    # path itself, so the .npy "cache" is written OVER the dataset folder and the Parquet is gone.
    # That is what happened to datasets/ei_luna*/natural: only the .npy files are left (valid, but the
    # pipeline then reports "missing"). Hence:
    # - v2 goes in directly through the .npy folder (load_clipsets reads the cache and deletes nothing else);
    # - the local dataset goes in by RELATIVE path with "/", which lands in CACHE/clipsets/<name> as it should.
    v2 = base.dataset_dir / "natural"
    assert all((v2 / c / "ends.npy").exists() for c in ("positive", "adversarial", "speech")), v2
    rel = LOCAL_TTS.relative_to(BASE).as_posix()
    import os
    os.chdir(BASE)
    assert any(Path(rel, "data").glob("train-*.parquet")), rel
    data = [str(v2), rel]
    cfg = base.model_copy(update={"model_name": NAME, "output_dir": HERE})
    print("datasets:", *data, sep="\n  ", flush=True)
    print(f"steps {cfg.steps}, target {cfg.target_fpph} FA/h at threshold 0.5", flush=True)

    t0 = time.perf_counter()
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    start = load_pretrained("standard").bake(cfg.wakeword)
    aug = default_aug(start)
    last = [0.0]

    def progress(i: int, n: int) -> None:
        if time.perf_counter() - last[0] > 60 or i == n:
            last[0] = time.perf_counter()
            print(f"  step {i}/{n} ({time.perf_counter() - t0:.0f} s)", flush=True)

    det = train(start, data, TrainConfig(steps=cfg.steps, aug=replace(aug, p_party=STANDARD_P_PARTY)),
                progress=progress)
    torch.save(det.state_dict(), cfg.runs_dir / "standard.pt")
    c = calibration_logit(det, target_fpph=cfg.target_fpph, aug=aug)
    print(f"calibration: score 0.5 = {cfg.target_fpph} FA/h (logit {c:.2f})", flush=True)
    meta = {"wake_word": cfg.wakeword, "language": cfg.language, "threshold": "0.5",
            "format": "livekit-wakeword-v2"}
    out = export_streaming(calibrate(det.cpu(), c), cfg.model_path("standard"), metadata=meta)
    print(f"model: {out} ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
