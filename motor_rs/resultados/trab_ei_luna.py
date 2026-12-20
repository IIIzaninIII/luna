"""Roda o main() do comparar/trabalhador.py sem alterá-lo, trocando só o modelo livekit."""
import sys
sys.argv = ["trabalhador.py", "livekit", "0.5"]
sys.path.insert(0, r"<project>\comparar")
import trabalhador as t
from livekit.wakeword import WakeWordModel

def criar():
    m = WakeWordModel(models=[r"<project>\treino\ei_luna\ei_luna.onnx"])
    return lambda x: max(m.predict(x).values())

t.criar_motor = criar
t.main()
