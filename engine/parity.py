"""Compares `luna_engine --wav` with livekit-wakeword in Python, frame by frame.

Run with the Python of the livekit venv:
    ..\\..\\livekit-wakeword\\.venv\\Scripts\\python.exe -W ignore -I parity.py MODEL.onnx FILE.wav RS.json [REF.json]

RS.json  = output of `luna_engine --wav FILE.wav --json RS.json --model MODEL.onnx`
REF.json = (optional) output of the comparison harness's scoring script (pontuar.py, outside this
           repository, Portuguese JSON keys) for the same file; checks max, t_max and detections
           at every threshold.
The Python scores are computed like that script does: a fresh WakeWordModel, ONNX Runtime with
1 thread and no spinning, blocks of 1280 samples.
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from livekit.wakeword import WakeWordModel

TOLERANCE = 1e-3


def python_scores(model, file):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    m = WakeWordModel(models=[Path(model)], sess_options=so)
    with wave.open(str(file), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return np.array([max(m.predict(audio[i:i + 1280]).values())
                     for i in range(0, len(audio) - 1280 + 1, 1280)], dtype=np.float64)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    model, file, rs_json, *rest = sys.argv[1:]
    rs = json.loads(Path(rs_json).read_text(encoding="utf-8"))["results"][0]
    py = python_scores(model, file)
    r = np.array(rs["scores"], dtype=np.float64)
    ok = True
    if len(r) != len(py):
        print(f"FAIL: {len(r)} frames in Rust, {len(py)} in Python")
        sys.exit(1)
    diff = np.abs(r - py)
    worst = int(diff.argmax())
    print(f"{Path(file).name}: {len(r)} frames; max diff {diff.max():.2e} (frame {worst}, "
          f"t={(worst + 1) * 0.08:.2f} s: rs={r[worst]:.6f} py={py[worst]:.6f}); mean diff {diff.mean():.2e}")
    if diff.max() > TOLERANCE:
        ok = False
        print(f"FAIL: difference above {TOLERANCE}")
    if rest:
        # the reference script's keys: resultados = results, nota = score, deteccoes = detections
        ref = json.loads(Path(rest[0]).read_text(encoding="utf-8"))["resultados"][0]["nota"]
        mine = rs["score"]
        for k in ("max", "t_max"):
            same = abs(ref[k] - mine[k]) <= (1e-3 if k == "max" else 1e-9)
            ok &= same
            print(f"  {k}: ref={ref[k]} rs={mine[k]} {'ok' if same else 'DIFFERENT'}")
        for thr, dets in ref["deteccoes"].items():
            same = dets == mine["detections"].get(thr)
            ok &= same
            if not same:
                print(f"  detections @{thr} DIFFERENT: ref={dets} rs={mine['detections'].get(thr)}")
        n05 = len(ref["deteccoes"]["0.5"])
        print(f"  detections at {len(ref['deteccoes'])} thresholds: {'identical' if ok else 'with differences'} "
              f"({n05} @0.5)")
    print("PARITY OK" if ok else "PARITY FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
