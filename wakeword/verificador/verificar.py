"""Verificador em segunda etapa do acionador "ei luna" (fase D).

Chamado só depois de um disparo do detector, com ~2,25 s de áudio (16 kHz, int16): 2 s antes e 0,25 s
depois do instante em que a nota passou do limiar. Política escolhida em resumir.py (ver RESULTADO.md):
  - detector (r1) com limiar baixo, LIMIAR_DETECTOR = 0,3;
  - nota de pico >= ACEITA_DIRETO (0,4): aceita sem conferir;
  - entre 0,3 e 0,4: aceita só se a voz parecer a do dono (CAM++ do 3D-Speaker, cosseno com o centróide
    do cadastro >= LIMIAR_VOZ = 0,25). Isso barra outras pessoas falando (o T3) com custo de ~28 ms.
  - Texto (Whisper) fica desligado: o tiny e o base quase nunca escrevem "luna" para "ei luna", e o
    large-v3-turbo escreve "Luna" também para o "ei lona" do usuário (ver RESULTADO.md).

Uso como biblioteca (intérprete do venv sherpa-onnx):
    v = Verificador()                           # carrega o modelo de voz e o cadastro
    ok, info = v.confirmar(audio_int16, nota)   # nota = pico do detector; info: {"voz": 0.71, ...}
Uso na linha de comando:
    python -I -X utf8 verificar.py cadastrar          # grava dados/cadastro_<voz>.npy
    python -I -X utf8 verificar.py arq.wav [...]      # julga cada arquivo
"""
from __future__ import annotations

import re
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

AQUI = Path(__file__).resolve().parent
MODELOS = AQUI / "modelos"
DADOS = AQUI / "dados"
TAXA = 16000

VOZES = {
    "campp": MODELOS / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    "resnet": MODELOS / "wespeaker_en_voxceleb_resnet34_LM.onnx",
}
WHISPERS = {
    t: tuple(MODELOS / f"sherpa-onnx-whisper-{t}" / f"{t}-{p}" for p in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"))
    for t in ("tiny", "base")
}
# Cortes padrão (ajustados em avaliar.py; ver RESULTADO.md)
VOZ_PADRAO, WHISPER_PADRAO = "campp", "base"
LIMIAR_DETECTOR, ACEITA_DIRETO, LIMIAR_VOZ = 0.3, 0.4, 0.25
ACEITAS = {"luna"}


def ler_wav(p) -> np.ndarray:
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == TAXA and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def normalizar(texto: str) -> list[str]:
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-z]+", t)


def texto_ok(texto: str) -> bool:
    return any(p in ACEITAS for p in normalizar(texto))


class Voz:
    def __init__(self, nome: str = VOZ_PADRAO, threads: int = 1):
        self.nome = nome
        self.ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(VOZES[nome]), num_threads=threads))
        cad = DADOS / f"cadastro_{nome}.npy"
        self.centro = np.load(cad) if cad.exists() else None

    def embedding(self, audio: np.ndarray) -> np.ndarray:
        s = self.ext.create_stream()
        s.accept_waveform(TAXA, audio.astype(np.float32) / 32768)
        s.input_finished()
        e = np.array(self.ext.compute(s), np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def similaridade(self, audio: np.ndarray) -> float:
        return float(self.embedding(audio) @ self.centro)

    def cadastrar(self, arquivos) -> np.ndarray:
        es = np.stack([self.embedding(ler_wav(a)) for a in arquivos])
        c = es.mean(axis=0)
        self.centro = c / np.linalg.norm(c)
        np.save(DADOS / f"cadastro_{self.nome}.npy", self.centro)
        return es


class Texto:
    def __init__(self, nome: str = WHISPER_PADRAO, threads: int = 2):
        enc, dec, tok = WHISPERS[nome]
        self.nome = nome
        self.rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(enc), decoder=str(dec), tokens=str(tok), language="pt", task="transcribe", num_threads=threads)

    def transcrever(self, audio: np.ndarray) -> str:
        s = self.rec.create_stream()
        s.accept_waveform(TAXA, audio.astype(np.float32) / 32768)
        self.rec.decode_stream(s)
        return s.result.text.strip()


class Verificador:
    def __init__(self, voz: str = VOZ_PADRAO, aceita_direto: float = ACEITA_DIRETO, limiar_voz: float = LIMIAR_VOZ,
                 whisper: str | None = None):
        self.voz, self.aceita_direto, self.limiar_voz = Voz(voz), aceita_direto, limiar_voz
        self.texto = Texto(whisper) if whisper else None  # opcional, só para experimentos
        assert self.voz.centro is not None, "rode 'verificar.py cadastrar' antes"

    def confirmar(self, audio: np.ndarray, nota: float = 0.0) -> tuple[bool, dict]:
        if nota >= self.aceita_direto:
            return True, {"nota": nota, "direto": True}
        t0 = time.perf_counter()
        sim = self.voz.similaridade(audio)
        info = {"nota": nota, "voz": round(sim, 3), "ms_voz": round((time.perf_counter() - t0) * 1e3)}
        ok = sim >= self.limiar_voz
        if ok and self.texto is not None:
            info["texto"] = self.texto.transcrever(audio)
            ok = texto_ok(info["texto"])
        return ok, info


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["cadastrar"]:
        arqs = sorted((DADOS / "cadastro").glob("*.wav"))
        for nome in VOZES:
            es = Voz(nome).cadastrar(arqs)
            sims = es @ (es.mean(0) / np.linalg.norm(es.mean(0)))
            print(f"{nome}: {len(arqs)} falas, similaridade ao centro: mín {sims.min():.2f}, mediana {np.median(sims):.2f}")
        return
    v = Verificador()
    for a in sys.argv[1:]:
        ok, info = v.confirmar(ler_wav(a))  # sem nota: confere sempre a voz
        print(f"{'ACEITA ' if ok else 'RECUSA '} {a}  {info}")


if __name__ == "__main__":
    main()
