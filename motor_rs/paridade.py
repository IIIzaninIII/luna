"""Compara o motor_rs --wav com o livekit-wakeword em Python, quadro a quadro.

Rode com o Python do venv do livekit:
    ..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -W ignore -I paridade.py MODELO.onnx ARQ.wav RS.json [REF.json]

RS.json  = saída de `motor_rs --wav ARQ.wav --json RS.json --modelo MODELO.onnx`
REF.json = (opcional) saída do fontes/testes/pontuar.py para o mesmo arquivo; confere máximo,
           t_max e detecções em todos os limiares.
As notas do Python saem como no pontuar.py: WakeWordModel novo, ONNX Runtime com 1 thread e sem
spinning, blocos de 1280 amostras.
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from livekit.wakeword import WakeWordModel

TOLERANCIA = 1e-3


def notas_python(modelo, arquivo):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    m = WakeWordModel(models=[Path(modelo)], sess_options=so)
    with wave.open(str(arquivo), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return np.array([max(m.predict(audio[i:i + 1280]).values())
                     for i in range(0, len(audio) - 1280 + 1, 1280)], dtype=np.float64)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modelo, arquivo, rs_json, *resto = sys.argv[1:]
    rs = json.loads(Path(rs_json).read_text(encoding="utf-8"))["resultados"][0]
    py = notas_python(modelo, arquivo)
    r = np.array(rs["notas"], dtype=np.float64)
    ok = True
    if len(r) != len(py):
        print(f"FALHA: {len(r)} quadros no Rust, {len(py)} no Python")
        sys.exit(1)
    dif = np.abs(r - py)
    pior = int(dif.argmax())
    print(f"{Path(arquivo).name}: {len(r)} quadros; dif. máx. {dif.max():.2e} (quadro {pior}, "
          f"t={(pior + 1) * 0.08:.2f} s: rs={r[pior]:.6f} py={py[pior]:.6f}); dif. média {dif.mean():.2e}")
    if dif.max() > TOLERANCIA:
        ok = False
        print(f"FALHA: diferença acima de {TOLERANCIA}")
    if resto:
        ref = json.loads(Path(resto[0]).read_text(encoding="utf-8"))["resultados"][0]["nota"]
        meu = rs["nota"]
        for k in ("max", "t_max"):
            igual = abs(ref[k] - meu[k]) <= (1e-3 if k == "max" else 1e-9)
            ok &= igual
            print(f"  {k}: ref={ref[k]} rs={meu[k]} {'ok' if igual else 'DIFERENTE'}")
        for lim, dets in ref["deteccoes"].items():
            igual = dets == meu["deteccoes"].get(lim)
            ok &= igual
            if not igual:
                print(f"  detecções @{lim} DIFERENTES: ref={dets} rs={meu['deteccoes'].get(lim)}")
        n05 = len(ref["deteccoes"]["0.5"])
        print(f"  detecções em {len(ref['deteccoes'])} limiares: {'iguais' if ok else 'com diferença'} "
              f"({n05} @0.5)")
    print("PARIDADE OK" if ok else "PARIDADE FALHOU")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
