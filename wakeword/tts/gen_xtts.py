"""Generates XTTS-v2 speech (coqui-tts, idiap fork) with the 58 built-in speakers, in Portuguese.
Run with .venv/xtts (PyTorch CUDA). Model license: Coqui Public Model License (non-commercial).

Usage: .venv/xtts/Scripts/python.exe -X utf8 gen_xtts.py
"""
from __future__ import annotations

import glob
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WAVS, Manifest  # noqa: E402
from texts import plan  # noqa: E402


def load():
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--coqui--XTTS-v2/snapshots/*"))[0]
    cfg = XttsConfig()
    cfg.load_json(f"{snap}/config.json")
    m = Xtts.init_from_config(cfg)
    m.load_checkpoint(cfg, checkpoint_dir=snap, use_deepspeed=False)
    m.cuda()
    m.eval()
    return m


def main() -> None:
    m = load()
    spk = m.speaker_manager.speakers
    voices = list(spk)
    man = Manifest("xtts")
    tasks = [t for t in plan("xtts", voices) if t["id"] not in man.done]
    print(f"xtts: {len(tasks)} to generate")
    with torch.inference_mode():
        for i, t in enumerate(tasks):
            rng = random.Random(t["seed"])
            temp = round(rng.uniform(0.6, 0.85), 3)
            torch.manual_seed(t["seed"])
            s = spk[t["voice_id"]]
            r = m.inference(t["text"], "pt", s["gpt_cond_latent"], s["speaker_embedding"],
                            temperature=temp, speed=t["speed"], enable_text_splitting=False)
            a = r["wav"]
            a = a.cpu().numpy() if hasattr(a, "cpu") else a
            man.save(t, a, 24000, {"model": "xtts_v2", "voice_name": t["voice_id"], "tts_input": t["text"],
                                   "tts_key": f"temperature={temp}"})
            if i % 200 == 0:
                print(f"  xtts {i}/{len(tasks)}", flush=True)
    man.close()


REF_TEXT = "hoje o dia está bonito, e eu vou caminhar no parque com os meus amigos."
N_REFS = 20


def refs() -> None:
    """~4 s references from 20 randomly drawn speakers, for F5-TTS to clone (output_wav/refs/)."""
    import soundfile as sf

    m = load()
    spk = m.speaker_manager.speakers
    chosen = random.Random(21).sample(sorted(spk), N_REFS)
    d = WAVS / "refs"
    d.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for n in chosen:
            torch.manual_seed(1)
            s = spk[n]
            r = m.inference(REF_TEXT, "pt", s["gpt_cond_latent"], s["speaker_embedding"], temperature=0.65)
            a = r["wav"]
            a = a.cpu().numpy() if hasattr(a, "cpu") else a
            sf.write(d / f"{n.replace(' ', '_')}.wav", a, 24000)
            print(n, round(len(a) / 24000, 2))


if __name__ == "__main__":
    refs() if sys.argv[1:] == ["refs"] else main()
