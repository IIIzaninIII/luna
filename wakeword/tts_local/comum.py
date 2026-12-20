"""Utilidades dos geradores: pastas, gravação a 16 kHz mono e manifesto JSONL retomável."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

AQUI = Path(__file__).resolve().parent
WAVS = AQUI / "saida_wav"
SR = 16000


def para_16k(a: np.ndarray, sr: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        a = soxr.resample(a, sr, SR).astype(np.float32)
    return a


def cortar_chiado(a: np.ndarray, sr: int, texto: str) -> tuple[np.ndarray, float]:
    """O Kokoro acrescenta uma fricativa (~5 kHz, 30-200 ms) no fim da fala, que soa como "lunas".
    Corta essa cauda com fade de 15 ms, salvo se a última palavra termina em som fricativo (s/z/x/r).
    Devolve (áudio, segundos cortados)."""
    import re
    import unicodedata

    ult = unicodedata.normalize("NFD", texto.lower())
    ult = re.sub(r"[^a-z ]", "", "".join(c for c in ult if unicodedata.category(c) != "Mn")).split()
    if not ult or ult[-1][-1] in "szxr":
        return a, 0.0
    a = np.asarray(a, dtype=np.float32)
    hop, win = sr // 100, sr // 50
    n = (len(a) - win) // hop
    if n < 10:
        return a, 0.0
    q = np.stack([a[i * hop: i * hop + win] for i in range(n)]).astype(np.float64)
    rd = 20 * np.log10(np.sqrt((q ** 2).mean(axis=1)) + 1e-9)
    S = np.abs(np.fft.rfft(q * np.hanning(win), axis=1))
    f = np.fft.rfftfreq(win, 1 / sr)
    cent = (S * f).sum(axis=1) / (S.sum(axis=1) + 1e-9)
    voz = np.flatnonzero(rd > rd.max() - 30)
    i = int(voz[-1])
    k = 0
    while i - k >= 0 and cent[i - k] > 3000 and rd[i - k] > rd.max() - 40:
        k += 1
    if not 3 <= k <= 20 or i - k < 0 or cent[i - k] > 2500:
        return a, 0.0
    corte = (i - k + 1) * hop + win // 2
    out = a[:corte].copy()
    fade = min(len(out), int(0.015 * sr))
    out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out, round((len(a) - corte) / sr, 3)


class Manifesto:
    """saida_wav/<provedor>.jsonl: uma linha por WAV gerado; tarefas já feitas são puladas."""

    def __init__(self, provedor: str):
        self.provedor = provedor
        self.dir = WAVS / provedor
        self.dir.mkdir(parents=True, exist_ok=True)
        self.arq = WAVS / f"{provedor}.jsonl"
        self.feitos: set[str] = set()
        if self.arq.exists():
            for linha in self.arq.read_text(encoding="utf-8").splitlines():
                if linha.strip():
                    self.feitos.add(json.loads(linha)["id"])
        self._f = self.arq.open("a", encoding="utf-8")
        self.t0 = time.perf_counter()
        self.segundos_audio = 0.0
        self.n = 0

    def salvar(self, tarefa: dict, audio: np.ndarray, sr: int, extra: dict | None = None) -> None:
        a = para_16k(audio, sr)
        pico = float(np.abs(a).max()) if len(a) else 0.0
        if pico > 0:
            a = a * (0.9 / pico)  # só evita saturar; o nível final é sorteado no montar_parquet
        caminho = self.dir / f"{tarefa['id']}.wav"
        sf.write(caminho, a, SR, subtype="PCM_16")
        reg = {**tarefa, **(extra or {}), "wav": str(caminho.relative_to(AQUI)).replace("\\", "/")}
        self._f.write(json.dumps(reg, ensure_ascii=False) + "\n")
        self._f.flush()
        self.feitos.add(tarefa["id"])
        self.segundos_audio += len(a) / SR
        self.n += 1

    def fechar(self) -> None:
        self._f.close()
        dt = time.perf_counter() - self.t0
        tempos = WAVS / "tempos.jsonl"
        with tempos.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"provedor": self.provedor, "falas": self.n, "segundos_parede": round(dt, 1),
                                "segundos_audio": round(self.segundos_audio, 1),
                                "quando": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
        print(f"{self.provedor}: {self.n} falas novas em {dt:.1f} s ({self.segundos_audio:.0f} s de áudio)")
