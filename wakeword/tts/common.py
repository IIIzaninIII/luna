"""Helpers for the generators: folders, writing 16 kHz mono and a resumable JSONL manifest."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

HERE = Path(__file__).resolve().parent
WAVS = HERE / "output_wav"
SR = 16000


def to_16k(a: np.ndarray, sr: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        a = soxr.resample(a, sr, SR).astype(np.float32)
    return a


def cut_hiss(a: np.ndarray, sr: int, text: str) -> tuple[np.ndarray, float]:
    """Kokoro adds a fricative (~5 kHz, 30-200 ms) at the end of the speech, which sounds like "lunas".
    Cuts that tail with a 15 ms fade, unless the last word ends in a fricative sound (s/z/x/r).
    Returns (audio, seconds cut)."""
    import re
    import unicodedata

    last = unicodedata.normalize("NFD", text.lower())
    last = re.sub(r"[^a-z ]", "", "".join(c for c in last if unicodedata.category(c) != "Mn")).split()
    if not last or last[-1][-1] in "szxr":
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
    voice = np.flatnonzero(rd > rd.max() - 30)
    i = int(voice[-1])
    k = 0
    while i - k >= 0 and cent[i - k] > 3000 and rd[i - k] > rd.max() - 40:
        k += 1
    if not 3 <= k <= 20 or i - k < 0 or cent[i - k] > 2500:
        return a, 0.0
    cut = (i - k + 1) * hop + win // 2
    out = a[:cut].copy()
    fade = min(len(out), int(0.015 * sr))
    out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out, round((len(a) - cut) / sr, 3)


class Manifest:
    """output_wav/<provider>.jsonl: one line per generated WAV; tasks already done are skipped."""

    def __init__(self, provider: str):
        self.provider = provider
        self.dir = WAVS / provider
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = WAVS / f"{provider}.jsonl"
        self.done: set[str] = set()
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.done.add(json.loads(line)["id"])
        self._f = self.file.open("a", encoding="utf-8")
        self.t0 = time.perf_counter()
        self.audio_seconds = 0.0
        self.n = 0

    def save(self, task: dict, audio: np.ndarray, sr: int, extra: dict | None = None) -> None:
        a = to_16k(audio, sr)
        peak = float(np.abs(a).max()) if len(a) else 0.0
        if peak > 0:
            a = a * (0.9 / peak)  # only avoids clipping; the final level is drawn in build_parquet
        path = self.dir / f"{task['id']}.wav"
        sf.write(path, a, SR, subtype="PCM_16")
        rec = {**task, **(extra or {}), "wav": str(path.relative_to(HERE)).replace("\\", "/")}
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._f.flush()
        self.done.add(task["id"])
        self.audio_seconds += len(a) / SR
        self.n += 1

    def close(self) -> None:
        self._f.close()
        dt = time.perf_counter() - self.t0
        timings = WAVS / "timings.jsonl"
        with timings.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"provider": self.provider, "utterances": self.n, "wall_s": round(dt, 1),
                                "audio_s": round(self.audio_seconds, 1),
                                "when": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
        print(f"{self.provider}: {self.n} new utterances in {dt:.1f} s ({self.audio_seconds:.0f} s of audio)")
