"""Trains our own "ei luna" standard model: the v2_tts recipe + the user's real recordings.

usage (livekit-wakeword interpreter):
  ..\\..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 train_standard.py [name] [--steps N] [--export-only]
      [--tv-noise SHARE]
  (--export-only: skips training and calibrates/exports the checkpoint already saved in runs/<name>/standard.pt)
  (--tv-noise 0.15: the training part of the owner's TV recording, collect/recordings/ambiente_tv.wav, makes up
   that share of the noise pool mixed into every batch and into calibration; the held-out last quarter is left out)

Datasets (same config as v2: <project>/treino/ei_luna_v2/ei_luna_v2.yaml, with the augmentation, calibration
and export of `livekit-wakeword train --type standard`, repeating `pipeline.run_train`):
- v2 (LiveKit TTS), through the leftover .npy folder;
- local TTS (tts/output), built by tts/build_parquet.py;
- cut real recordings (collect/parquet_real), built by collect/cut.py.
The Parquet datasets are passed by RELATIVE path with "/": with an absolute Windows path,
`load_clipsets` (wakeword_train/data.py:97) writes its .npy cache over the folder and deletes the Parquet.
Writes models/<name>.onnx (default ei_luna_r1) and train/<name>/ (checkpoint, log).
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
from livekit.wakeword_train.export import calibrate, export_streaming
from livekit.wakeword_train.loop import TrainConfig, calibration_logit, default_aug, train
from livekit.wakeword_train.pipeline import STANDARD_P_PARTY

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASE = REPO.parents[1]  # the folder that holds this repository and the engines' venvs
V2 = BASE / "treino" / "ei_luna_v2" / "ei_luna_v2.yaml"  # config of the v2 run, outside this repository
EXTRAS = [REPO / "tts" / "output", REPO / "collect" / "parquet_real"]
TV = REPO / "collect" / "recordings" / "ambiente_tv.wav"


def add_tv_noise(share: float) -> None:
    """Adds the training part of the TV recording to livekit's noise pool (MUSAN + DNS, ~7.9 h), repeated
    until it is `share` of the pool. Same split as collect/cut.py: 4 s chunks from `ambient_s`, the last
    quarter is the held-out test set and is left out. Normalized like the pool (RMS 0.1)."""
    import json
    import math
    import wave

    import numpy as np
    from livekit.wakeword_train import data as D

    meta = json.loads(TV.with_suffix(".json").read_text(encoding="utf-8"))
    with wave.open(str(TV), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    start, n = int(meta["ambient_s"] * 16000), 4 * 16000
    n_chunks = (len(audio) - start - n) // n + 1
    tv = audio[start: start + int(n_chunks * 0.75) * n].astype(np.float32) / 32768
    tv = (tv / math.sqrt(float((tv ** 2).mean()) + 1e-12) * 0.1).astype(np.float16)
    base = np.asarray(D.noise_pool())
    reps = math.ceil(share * len(base) / (1 - share) / len(tv))
    pool = np.concatenate([base, np.tile(tv, reps)])
    D.noise_pool = lambda: pool  # the loop and the calibration call D.noise_pool() at run time
    print(f"noise pool: {len(base) / 16000 / 3600:.2f} h + TV {len(tv) / 16000 / 60:.1f} min x {reps} "
          f"= {len(tv) * reps / len(pool):.0%} TV", flush=True)


def read_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="train_standard.py", allow_abbrev=False)
    parser.add_argument("name", nargs="?", default="ei_luna_r1")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--tv-noise", type=float, metavar="SHARE")
    return parser.parse_args(argv)


def main() -> None:
    args = read_args(sys.argv[1:])
    name = args.name
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    base = load_config(V2)
    steps = base.steps if args.steps is None else args.steps
    if args.tv_noise is not None:
        add_tv_noise(args.tv_noise)

    v2 = base.dataset_dir / "natural"
    assert all((v2 / c / "ends.npy").exists() for c in ("positive", "adversarial", "speech")), v2
    os.chdir(BASE)
    rels = [e.relative_to(BASE).as_posix() for e in EXTRAS]
    for r in rels:
        assert any(Path(r, "data").glob("train-*.parquet")), r
        backup = Path(r + "_copy")  # safety copy, just in case
        if not backup.exists():
            shutil.copytree(r, backup)
    data = [str(v2), *rels]
    out_dir = HERE / name
    cfg = base.model_copy(update={"model_name": name, "output_dir": out_dir, "steps": steps})
    print("datasets:", *data, sep="\n  ", flush=True)
    print(f"steps {cfg.steps}, target {cfg.target_fpph} FA/h at threshold 0.5", flush=True)

    t0 = time.perf_counter()
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)  # export_streaming does not create the folder
    start = load_pretrained("standard").bake(cfg.wakeword)
    aug = default_aug(start)
    last = [0.0]

    def progress(i: int, n: int) -> None:
        if time.perf_counter() - last[0] > 60 or i == n:
            last[0] = time.perf_counter()
            print(f"  step {i}/{n} ({time.perf_counter() - t0:.0f} s)", flush=True)

    if args.export_only:
        det = start
        det.load_state_dict(torch.load(cfg.runs_dir / "standard.pt", map_location="cpu"))
        det = det.to("cuda" if torch.cuda.is_available() else "cpu")
    else:
        det = train(start, data, TrainConfig(steps=cfg.steps, aug=replace(aug, p_party=STANDARD_P_PARTY)),
                    progress=progress)
        torch.save(det.state_dict(), cfg.runs_dir / "standard.pt")
    c = calibration_logit(det, target_fpph=cfg.target_fpph, aug=aug)
    print(f"calibration: score 0.5 = {cfg.target_fpph} FA/h (logit {c:.2f})", flush=True)
    meta = {"wake_word": cfg.wakeword, "language": cfg.language, "threshold": "0.5",
            "format": "livekit-wakeword-v2"}
    out = export_streaming(calibrate(det.cpu(), c), cfg.model_path("standard"), metadata=meta)
    final = REPO / "models" / f"{name}.onnx"
    shutil.copy2(out, final)
    print(f"model: {final} ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
