"""Fase D, passo 1: monta os "eventos" que o verificador vai julgar, com o detector r1 em limiar baixo.

Um evento é o que o motor entregaria ao verificador: o áudio de [t − ANTES, t + DEPOIS] em volta do
instante t em que a nota do r1 passa do limiar (com 2 s de intervalo mínimo entre disparos, como o
Portao do motor_rs). Fontes:
  - treino: gravações reais de treino (r0, sem as emendadas), só para ajustar cortes;
  - reservadas: coleta/cortes/teste (nunca treinadas);
  - t4: fontes/testes/dados/t4_ei_luna (perto, tv, baixo, confusas), outro dia;
  - ao_vivo: as duas gravações do roteiro (motor_rs/resultados);
  - t3: disparos do r1 no limiar nas 16 h de MLS pt (de resultados/t3_ei_luna_r1_[ab].json);
  - impostores: trechos aleatórios do MLS e do ambiente com TV, sem detector (só para a voz).
Grava dados/eventos/*.wav, dados/eventos.json e dados/cadastro/*.wav (positivas isoladas de treino,
para cadastrar a voz).

uso (intérprete do livekit-wakeword): python -I -X utf8 preparar.py [--limiar 0.3]
"""
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from livekit.wakeword import WakeWordModel

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent.parent
MODELO = BASE / "acionador" / "modelos" / "ei_luna_r1.onnx"
TAXA, BLOCO = 16000, 1280
ANTES, DEPOIS = 2.0, 0.25
INTERVALO = 2.0
DADOS = AQUI / "dados"
T4 = BASE / "fontes" / "testes" / "dados" / "t4_ei_luna"
T3 = BASE / "fontes" / "testes" / "dados" / "t3" / "wav"
RES = BASE / "fontes" / "testes" / "resultados"
VIVO = BASE / "acionador" / "motor_rs" / "resultados"
TESTE = BASE / "acionador" / "coleta" / "cortes" / "teste"
PARQUET = BASE / "acionador" / "coleta" / "parquet_reais" / "data"


def ler_wav(p):
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == TAXA and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def gravar_wav(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(TAXA)
        w.writeframes(np.asarray(a, np.int16).tobytes())


def notas(audio):
    """Nota do r1 por bloco de 80 ms; o instante de cada nota é o fim do bloco."""
    m = WakeWordModel(models=[str(MODELO)])
    x = np.pad(audio, (0, -len(audio) % BLOCO))
    return np.array([max(m.predict(x[i:i + BLOCO]).values()) for i in range(0, len(x), BLOCO)])


def disparos(n, limiar):
    ts, ult = [], -1e9
    for i, v in enumerate(n):
        t = (i + 1) * BLOCO / TAXA
        if v >= limiar and t - ult >= INTERVALO:
            ts.append((round(t, 2), float(n[i:i + 6].max())))  # nota: pico logo depois do disparo
            ult = t
    return ts


def janela(audio, t):
    a, b = int((t - ANTES) * TAXA), int((t + DEPOIS) * TAXA)
    x = audio[max(a, 0):min(b, len(audio))]
    return np.pad(x, (max(-a, 0), max(b - len(audio), 0)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    limiar = float(sys.argv[sys.argv.index("--limiar") + 1]) if "--limiar" in sys.argv else 0.3
    eventos = []

    def novo(fonte, nome, audio, t, nota, esperado, **extra):
        arq = f"{fonte}/{nome}_{t:07.2f}.wav"
        gravar_wav(DADOS / "eventos" / arq, janela(audio, t))
        eventos.append({"arquivo": arq, "fonte": fonte, "t": t, "nota": round(nota, 4), "esperado": esperado, **extra})

    # 1. treino (gravações reais r0) e cadastro de voz
    n_cad = 0
    for f in sorted(PARQUET.glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            if not r["id"].endswith("-r0") or "emenda" in r["id"] or r["category"] == "speech":
                continue
            audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
            assert sr == TAXA
            nome = r["id"][len("real-"):-len("-r0")]
            if r["label"] == 1 and r["text_form"] == "isolated" and r["text"] == "ei luna":
                gravar_wav(DADOS / "cadastro" / f"{nome}.wav", audio)
                n_cad += 1
            x = np.concatenate([np.zeros(TAXA, np.int16), audio])
            d = disparos(notas(x), limiar)[:1]
            for t, nota in d:
                novo("treino", nome, x, t, nota, "aceitar" if r["label"] == 1 else "recusar", texto=r["text"])
    print(f"cadastro: {n_cad} falas; eventos de treino: {len(eventos)}")

    # 2. reservadas
    for it in json.loads((TESTE / "teste.json").read_text(encoding="utf-8")):
        x = np.concatenate([np.zeros(TAXA, np.int16), ler_wav(TESTE / it["arquivo"])])
        for t, nota in disparos(notas(x), limiar)[:1]:
            novo("reservadas", Path(it["arquivo"]).stem, x, t, nota, "aceitar" if it["label"] == 1 else "recusar",
                 texto=it["texto"], sessao=it["sessao"], corrida=it.get("corrida", False))

    # 3. T4 antigo (falas[0] das confusas é "ei luna" dito por engano: conta como positiva)
    for c in ("perto", "tv", "baixo", "confusas"):
        meta = json.loads((T4 / f"{c}.json").read_text(encoding="utf-8"))
        audio = ler_wav(T4 / f"{c}.wav")
        for t, nota in disparos(notas(audio), limiar):
            i = next((k for k, a in enumerate(meta["avisos_s"]) if a <= t < a + 4.5), None)
            if c == "confusas":
                esp, txt = ("aceitar", "ei luna (lista: ei lua)") if i == 0 else ("recusar", meta["falas"][i] if i is not None else "?")
            else:
                esp, txt = ("aceitar", "ei luna") if i is not None else ("recusar", "fora da janela")
            novo("t4", c, audio, t, nota, esp, texto=txt, sessao=c, fala=i)

    # 4. ao vivo (positivas = perto de um disparo do r1 a 0,4, que já foram conferidos um a um)
    for g in ("ao_vivo_2", "ao_vivo_3_v2_tts"):
        audio = ler_wav(VIVO / f"{g}.wav")
        ref = json.loads((VIVO / f"{g}_notas_r1.json").read_text(encoding="utf-8"))["resultados"][0]["nota"]["deteccoes"]["0.4"]
        for t, nota in disparos(notas(audio), limiar):
            esp = "aceitar" if any(abs(t - r) < 1.5 for r in ref) else "conferir"
            novo("ao_vivo", g, audio, t, nota, esp, texto="")

    # 5. T3: disparos já calculados pelo pontuar.py (grade de limiares de 0,1)
    chave = f"{limiar:.1f}".rstrip("0").rstrip(".") if limiar * 10 % 1 == 0 else None
    n_t3 = 0
    for parte in "ab":
        for r in json.loads((RES / f"t3_ei_luna_r1_{parte}.json").read_text(encoding="utf-8"))["resultados"]:
            ts = r["nota"]["deteccoes"].get(chave or "", [])
            if ts:
                audio = ler_wav(T3 / r["arquivo"])
                for t in ts:
                    novo("t3", Path(r["arquivo"]).stem, audio, t, 0.0, "recusar", texto="(MLS)")
                    n_t3 += 1
    print(f"t3: {n_t3} disparos a {chave}")

    # 6. impostores para a voz: 2,25 s aleatórios do MLS (um por arquivo, até 120) e do ambiente com TV
    rng = np.random.default_rng(7)
    for p in sorted(T3.glob("*.wav"))[:120]:
        audio = ler_wav(p)
        t = float(rng.uniform(ANTES + 5, len(audio) / TAXA - 5))
        novo("impostores", "mls_" + p.stem, audio, round(t, 2), 0.0, "recusar", texto="(MLS)")
    for p in sorted(TESTE.glob("ambiente*.wav")):  # trechos de 4 s reservados (silêncio, TV, música)
        audio = ler_wav(p)
        novo("impostores", p.stem, audio, round(len(audio) / TAXA - DEPOIS, 2), 0.0, "recusar", texto="(ambiente)")

    (DADOS / "eventos.json").write_text(json.dumps(eventos, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(Counter((e["fonte"], e["esperado"]) for e in eventos))


if __name__ == "__main__":
    main()
