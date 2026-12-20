"""Gera as falas do XTTS-v2 (coqui-tts, fork idiap) com os 58 locutores embutidos, em português.
Rodar com .venv/xtts (PyTorch CUDA). Licença do modelo: Coqui Public Model License (não comercial).

Uso: .venv/xtts/Scripts/python.exe -X utf8 gerar_xtts.py
"""
from __future__ import annotations

import glob
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import Manifesto  # noqa: E402
from textos import planejar  # noqa: E402


def carregar():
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
    m = carregar()
    spk = m.speaker_manager.speakers
    vozes = list(spk)
    man = Manifesto("xtts")
    tarefas = [t for t in planejar("xtts", vozes) if t["id"] not in man.feitos]
    print(f"xtts: {len(tarefas)} a gerar")
    with torch.inference_mode():
        for i, t in enumerate(tarefas):
            rng = random.Random(t["seed"])
            temp = round(rng.uniform(0.6, 0.85), 3)
            torch.manual_seed(t["seed"])
            s = spk[t["voice_id"]]
            r = m.inference(t["text"], "pt", s["gpt_cond_latent"], s["speaker_embedding"],
                            temperature=temp, speed=t["speed"], enable_text_splitting=False)
            a = r["wav"]
            a = a.cpu().numpy() if hasattr(a, "cpu") else a
            man.salvar(t, a, 24000, {"model": "xtts_v2", "voice_name": t["voice_id"], "tts_input": t["text"],
                                     "tts_key": f"temperature={temp}"})
            if i % 200 == 0:
                print(f"  xtts {i}/{len(tarefas)}", flush=True)
    man.fechar()


REF_TEXTO = "hoje o dia está bonito, e eu vou caminhar no parque com os meus amigos."
N_REFS = 20


def refs() -> None:
    """Referências de ~4 s de 20 locutores sorteados, para o F5-TTS clonar (saida_wav/refs/)."""
    import soundfile as sf

    m = carregar()
    spk = m.speaker_manager.speakers
    escolhidos = random.Random(21).sample(sorted(spk), N_REFS)
    d = Manifesto.__init__.__globals__["WAVS"] / "refs"
    d.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for n in escolhidos:
            torch.manual_seed(1)
            s = spk[n]
            r = m.inference(REF_TEXTO, "pt", s["gpt_cond_latent"], s["speaker_embedding"], temperature=0.65)
            a = r["wav"]
            a = a.cpu().numpy() if hasattr(a, "cpu") else a
            sf.write(d / f"{n.replace(' ', '_')}.wav", a, 24000)
            print(n, round(len(a) / 24000, 2))


if __name__ == "__main__":
    refs() if sys.argv[1:] == ["refs"] else main()
