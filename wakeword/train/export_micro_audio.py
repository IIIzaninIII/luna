"""Phase F: exports the micro model with the log-mel INSIDE the ONNX, with the same interface as the standard model.

livekit's `<name>_micro.onnx` takes log-mels (the ESP32 computes the spectrum in C). So that the engine can
load the micro with the same code as the standard model (`Livekit` in detector.rs), this script wraps it:
  inputs   `chunk` (1, 1280) float audio + `a` (1, 352) the last samples of the previous block
           + s0..sK (micro states)
  outputs  `score`, `a_out`, s<i>_out
The log-mel is the training `LogMel` (causal 512-point STFT with a right-aligned window, 40 mels), so the
result matches livekit's `MicroRuntime` (checked at the end on a real clip).

usage (livekit-wakeword interpreter):
  ..\\..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -X utf8 export_micro_audio.py [teacher]
Reads ~/.cache/livekit-wakeword/runs/<teacher>/micro.pt (already calibrated) and writes
models/<teacher>_micro_audio.onnx.
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from livekit.wakeword_train.config import load_config
from livekit.wakeword_train.encoders import load_pretrained
from livekit.wakeword_train.micro import MicroRuntime, StreamingMicro, _export_form, _simplify

from train_standard import BASE, REPO, V2

CTX = 512 - 160  # samples of the previous block that the 8 log-mel frames see


class MicroAudio(nn.Module):
    def __init__(self, m: StreamingMicro) -> None:
        super().__init__()
        self.m = m
        self.mel = m.enc.frontend

    def forward(self, chunk: torch.Tensor, a: torch.Tensor, *s: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = torch.cat([a, chunk], dim=1)  # (1, 352 + 1280): the same 8 LogMel frames, streamed
        f = F.conv1d(x[:, None], self.mel.basis, stride=self.mel.hop)  # (1, 514, 8)
        nb = self.mel.n_fft // 2 + 1
        p = f[:, :nb].pow(2) + f[:, nb:].pow(2)
        mel = self.mel.compress(p.transpose(1, 2) @ self.mel.fb)  # (1, 8, 40)
        out = self.m(mel, *s)
        return (out[0], x[:, -CTX:], *out[1:])


def main() -> None:
    teacher = sys.argv[1] if len(sys.argv) > 1 else "ei_luna_r2"
    cfg = load_config(V2).model_copy(update={"model_name": teacher})
    det = load_pretrained("micro").bake(cfg.wakeword)
    det.load_state_dict(torch.load(cfg.runs_dir / "micro.pt", map_location="cpu"))
    m = StreamingMicro(_export_form(det)).eval()
    w = MicroAudio(m).eval()
    out = REPO / "models" / f"{teacher}_micro_audio.onnx"
    names = m.names
    torch.onnx.export(
        w,
        (torch.zeros(1, 1280), torch.zeros(1, CTX), *m.zero_state()),
        str(out),
        input_names=["chunk", "a", *names],
        output_names=["score", "a_out", *[f"{n}_out" for n in names]],
        opset_version=17,
        dynamo=False,
    )
    _simplify(out)
    print(f"model: {out} ({out.stat().st_size / 1e3:.0f} kB, {len(names)} states + a)")

    # check: the same clip through MicroRuntime (host mel) and through the new ONNX, streamed
    import onnxruntime as ort
    import soundfile as sf

    clip = next((BASE / "fontes" / "testes" / "dados" / "t4_ei_luna").glob("perto*.wav"))  # outside the repo
    audio, sr = sf.read(clip, dtype="float32")
    assert sr == 16000
    audio = audio[: 30 * 16000]
    ref = MicroRuntime(REPO / "models" / f"{teacher}_micro.onnx").scores(audio)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    state = {i.name: np.zeros(i.shape, np.float32) for i in ins[1:]}
    out_names = [o.name for o in sess.get_outputs()]

    def step(q: np.ndarray) -> float:
        o = sess.run(None, {"chunk": q[None], **state})
        for name, v in zip(out_names[1:], o[1:]):
            state[name.removesuffix("_out")] = v
        return float(o[0].reshape(-1)[0])

    for _ in range(25):  # warm-up: 2 s of silence, like MicroRuntime and the engine
        step(np.zeros(1280, np.float32))
    new = np.array([step(audio[i:i + 1280]) for i in range(0, len(audio) - 1279, 1280)], np.float32)
    n = min(len(ref), len(new))
    print(f"check on {clip.name} (30 s): max difference {np.abs(ref[:n] - new[:n]).max():.2e}, "
          f"max score {ref.max():.3f} / {new.max():.3f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
