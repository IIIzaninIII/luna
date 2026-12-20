"""Gera falas com F5-TTS + checkpoint pt-BR da comunidade (firstpixel/F5-TTS-pt-br, CC-BY-NC-4.0),
clonando as referências de 20 locutores do XTTS (saida_wav/refs/, criadas por `gerar_xtts.py refs`).
O timbre é o do locutor XTTS, mas a articulação e os artefatos são de outro modelo. voice_id = "f5:<locutor>",
para o montar_parquet mandar o clone para o mesmo lado (treino/teste) do locutor original.
Rodar com .venv/f5.

Uso: .venv/f5/Scripts/python.exe -X utf8 gerar_f5.py [n_tarefas_para_teste]
"""
from __future__ import annotations

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import WAVS, Manifesto  # noqa: E402
from textos import planejar_extra  # noqa: E402

REF_TEXTO = "hoje o dia está bonito, e eu vou caminhar no parque com os meus amigos."
N_POS, N_NEG = 500, 25  # positivas no total e negativas por confusável


def _ler_audio(caminho, *a, **k):
    """torchaudio.load sem torchcodec/FFmpeg (só lemos WAV): devolve (tensor [canais, n], sr)."""
    import soundfile as sf
    import torch

    x, sr = sf.read(str(caminho), dtype="float32", always_2d=True)
    return torch.from_numpy(x.T.copy()), sr


def main() -> None:
    import f5_tts
    import torchaudio

    torchaudio.load = _ler_audio
    from f5_tts.api import F5TTS

    snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--firstpixel--F5-TTS-pt-br/snapshots/*"))[0]
    vocab = os.path.join(list(f5_tts.__path__)[0], "infer", "examples", "vocab.txt")
    tts = F5TTS(model="F5TTS_Base", ckpt_file=f"{snap}/pt-br/model_last.safetensors", vocab_file=vocab,
                device="cuda")
    refs = {os.path.basename(p)[:-4].replace("_", " "): p for p in glob.glob(str(WAVS / "refs" / "*.wav"))}
    vozes = [f"f5:{n}" for n in sorted(refs)]
    man = Manifesto("f5")
    tarefas = [t for t in planejar_extra("f5", vozes, N_POS, N_NEG) if t["id"] not in man.feitos]
    if sys.argv[1:]:
        tarefas = tarefas[: int(sys.argv[1])]
    print(f"f5: {len(tarefas)} a gerar")
    for i, t in enumerate(tarefas):
        txt = t["text"].lower()
        wav, sr, _ = tts.infer(refs[t["voice_id"][3:]], REF_TEXTO, txt, show_info=lambda *a, **k: None,
                               progress=None, speed=t["speed"], nfe_step=32, seed=t["seed"])
        man.salvar(t, wav, sr, {"model": "F5TTS_Base+firstpixel/F5-TTS-pt-br", "voice_name": t["voice_id"],
                                "tts_input": txt, "tts_key": "nfe=32;ref=xtts"})
        if i % 100 == 0:
            print(f"  f5 {i}/{len(tarefas)}", flush=True)
    man.fechar()


if __name__ == "__main__":
    main()
