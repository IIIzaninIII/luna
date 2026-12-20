"""Fase D, passo 2: roda as duas vozes e os dois Whispers em todos os eventos de preparar.py e grava
dados/avaliacao.json (similaridade de cada voz, transcrição de cada Whisper e tempos). O resumo e a
escolha de cortes ficam em resumir.py.

uso (intérprete do sherpa-onnx): python -I -X utf8 avaliar.py
"""
import json
import sys
import time

from verificar import DADOS, VOZES, WHISPERS, Texto, Voz, ler_wav


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    eventos = json.loads((DADOS / "eventos.json").read_text(encoding="utf-8"))
    audios = [ler_wav(DADOS / "eventos" / e["arquivo"]) for e in eventos]
    for nome in VOZES:
        v, t0 = Voz(nome), time.perf_counter()
        for e, a in zip(eventos, audios):
            e[f"voz_{nome}"] = round(v.similaridade(a), 4)
        print(f"voz {nome}: {(time.perf_counter() - t0) / len(eventos) * 1e3:.0f} ms por evento", flush=True)
    for nome in WHISPERS:
        w, t0 = Texto(nome), time.perf_counter()
        for e, a in zip(eventos, audios):
            e[f"txt_{nome}"] = w.transcrever(a)
        print(f"whisper {nome}: {(time.perf_counter() - t0) / len(eventos) * 1e3:.0f} ms por evento", flush=True)
    (DADOS / "avaliacao.json").write_text(json.dumps(eventos, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
