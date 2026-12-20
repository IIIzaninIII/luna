"""Generates speech with F5-TTS + a community pt-BR checkpoint (firstpixel/F5-TTS-pt-br, CC-BY-NC-4.0),
cloning the references of 20 XTTS speakers (output_wav/refs/, created by `gen_xtts.py refs`).
The timbre is the XTTS speaker's, but the articulation and artifacts come from another model.
voice_id = "f5:<speaker>", so build_parquet puts the clone on the same side (train/test) as the original
speaker. Run with .venv/f5.

Usage: .venv/f5/Scripts/python.exe -X utf8 gen_f5.py [n_tasks_for_a_test_run]
"""
from __future__ import annotations

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WAVS, Manifest  # noqa: E402
from texts import plan_extra  # noqa: E402

REF_TEXT = "hoje o dia está bonito, e eu vou caminhar no parque com os meus amigos."
N_POS, N_NEG = 500, 25  # positives in total and negatives per confusable


def _read_audio(path, *a, **k):
    """torchaudio.load without torchcodec/FFmpeg (we only read WAV): returns (tensor [channels, n], sr)."""
    import soundfile as sf
    import torch

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(x.T.copy()), sr


def main() -> None:
    import f5_tts
    import torchaudio

    torchaudio.load = _read_audio
    from f5_tts.api import F5TTS

    snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--firstpixel--F5-TTS-pt-br/snapshots/*"))[0]
    vocab = os.path.join(list(f5_tts.__path__)[0], "infer", "examples", "vocab.txt")
    tts = F5TTS(model="F5TTS_Base", ckpt_file=f"{snap}/pt-br/model_last.safetensors", vocab_file=vocab,
                device="cuda")
    refs = {os.path.basename(p)[:-4].replace("_", " "): p for p in glob.glob(str(WAVS / "refs" / "*.wav"))}
    voices = [f"f5:{n}" for n in sorted(refs)]
    man = Manifest("f5")
    tasks = [t for t in plan_extra("f5", voices, N_POS, N_NEG) if t["id"] not in man.done]
    if sys.argv[1:]:
        tasks = tasks[: int(sys.argv[1])]
    print(f"f5: {len(tasks)} to generate")
    for i, t in enumerate(tasks):
        txt = t["text"].lower()
        wav, sr, _ = tts.infer(refs[t["voice_id"][3:]], REF_TEXT, txt, show_info=lambda *a, **k: None,
                               progress=None, speed=t["speed"], nfe_step=32, seed=t["seed"])
        man.save(t, wav, sr, {"model": "F5TTS_Base+firstpixel/F5-TTS-pt-br", "voice_name": t["voice_id"],
                              "tts_input": txt, "tts_key": "nfe=32;ref=xtts"})
        if i % 100 == 0:
            print(f"  f5 {i}/{len(tasks)}", flush=True)
    man.close()


if __name__ == "__main__":
    main()
