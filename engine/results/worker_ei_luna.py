"""Runs main() of the comparison harness's worker (comparar/trabalhador.py, outside this repository)
without changing it, swapping only the livekit model for the v1 "ei luna"."""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]  # the folder that holds this repository and comparar/
sys.argv = ["trabalhador.py", "livekit", "0.5"]
sys.path.insert(0, str(BASE / "comparar"))
import trabalhador as t
from livekit.wakeword import WakeWordModel

def create():
    m = WakeWordModel(models=[str(BASE / "treino" / "ei_luna" / "ei_luna.onnx")])
    return lambda x: max(m.predict(x).values())

t.criar_motor = create
t.main()
