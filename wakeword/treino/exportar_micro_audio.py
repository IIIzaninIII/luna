"""Fase F: exporta o micro com o log-mel DENTRO do ONNX, na mesma interface do modelo standard.

O `<nome>_micro.onnx` do livekit recebe log-mels (o ESP32 calcula o espectro em C). Para o motor_rs
carregar o micro com o mesmo código do standard (`Livekit` em detector.rs), este script embrulha:
  entradas  `chunk` (1, 1280) áudio float + `a` (1, 352) as últimas amostras do bloco anterior
            + s0..sK (estados do micro)
  saídas    `score`, `a_out`, s<i>_out
O log-mel é o `LogMel` do treino (STFT causal de 512 com janela alinhada à direita, 40 mels), então o
resultado é igual ao `MicroRuntime` do livekit (conferido no fim com um clipe real).

uso (intérprete do livekit-wakeword):
  ..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -X utf8 exportar_micro_audio.py [professor]
Lê ~/.cache/livekit-wakeword/runs/<professor>/micro.pt (já calibrado) e grava
modelos/<professor>_micro_audio.onnx.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from livekit.wakeword_train.config import load_config
from livekit.wakeword_train.encoders import load_pretrained
from livekit.wakeword_train.micro import MicroRuntime, StreamingMicro, _export_form, _simplify

from treinar import ACIONADOR, BASE, V2

CTX = 512 - 160  # amostras do bloco anterior que os 8 quadros do log-mel enxergam


class MicroAudio(nn.Module):
    def __init__(self, m: StreamingMicro) -> None:
        super().__init__()
        self.m = m
        self.mel = m.enc.frontend

    def forward(self, chunk: torch.Tensor, a: torch.Tensor, *s: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = torch.cat([a, chunk], dim=1)  # (1, 352 + 1280): os mesmos 8 quadros do LogMel em fluxo
        f = F.conv1d(x[:, None], self.mel.basis, stride=self.mel.hop)  # (1, 514, 8)
        nb = self.mel.n_fft // 2 + 1
        p = f[:, :nb].pow(2) + f[:, nb:].pow(2)
        mel = self.mel.compress(p.transpose(1, 2) @ self.mel.fb)  # (1, 8, 40)
        out = self.m(mel, *s)
        return (out[0], x[:, -CTX:], *out[1:])


def main() -> None:
    professor = sys.argv[1] if len(sys.argv) > 1 else "ei_luna_r2"
    cfg = load_config(V2).model_copy(update={"model_name": professor})
    det = load_pretrained("micro").bake(cfg.wakeword)
    det.load_state_dict(torch.load(cfg.runs_dir / "micro.pt", map_location="cpu"))
    m = StreamingMicro(_export_form(det)).eval()
    w = MicroAudio(m).eval()
    saida = ACIONADOR / "modelos" / f"{professor}_micro_audio.onnx"
    nomes = m.names
    torch.onnx.export(
        w,
        (torch.zeros(1, 1280), torch.zeros(1, CTX), *m.zero_state()),
        str(saida),
        input_names=["chunk", "a", *nomes],
        output_names=["score", "a_out", *[f"{n}_out" for n in nomes]],
        opset_version=17,
        dynamo=False,
    )
    _simplify(saida)
    print(f"modelo: {saida} ({saida.stat().st_size / 1e3:.0f} kB, {len(nomes)} estados + a)")

    # conferência: mesmo clipe pelo MicroRuntime (mel no host) e pelo ONNX novo em fluxo
    import onnxruntime as ort
    import soundfile as sf

    clipe = next((BASE / "fontes" / "testes" / "dados" / "t4_ei_luna").glob("perto*.wav"))
    audio, sr = sf.read(clipe, dtype="float32")
    assert sr == 16000
    audio = audio[: 30 * 16000]
    ref = MicroRuntime(ACIONADOR / "modelos" / f"{professor}_micro.onnx").scores(audio)
    sess = ort.InferenceSession(str(saida), providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    estado = {i.name: np.zeros(i.shape, np.float32) for i in ins[1:]}
    nomes_saida = [o.name for o in sess.get_outputs()]

    def passo(q: np.ndarray) -> float:
        o = sess.run(None, {"chunk": q[None], **estado})
        for nome, v in zip(nomes_saida[1:], o[1:]):
            estado[nome.removesuffix("_out")] = v
        return float(o[0].reshape(-1)[0])

    for _ in range(25):  # aquecimento: 2 s de silêncio, como o MicroRuntime e o motor_rs
        passo(np.zeros(1280, np.float32))
    novo = np.array([passo(audio[i:i + 1280]) for i in range(0, len(audio) - 1279, 1280)], np.float32)
    n = min(len(ref), len(novo))
    print(f"conferência em {clipe.name} (30 s): diferença máxima {np.abs(ref[:n] - novo[:n]).max():.2e}, "
          f"nota máx. {ref.max():.3f} / {novo.max():.3f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
