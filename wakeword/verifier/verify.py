"""Second-stage verifier for the "ei luna" wake word (phase D).

Called only after a detector trigger, with ~2.25 s of audio (16 kHz, int16): 2 s before and 0.25 s
after the time the score went above the threshold. Policy chosen in summarize.py (see RESULTS.md):
  - detector (r1) at a low threshold, DETECTOR_THRESHOLD = 0.3;
  - peak score >= ACCEPT_DIRECT (0.4): accepted without checking;
  - between 0.3 and 0.4: accepted only if the voice looks like the owner's (3D-Speaker CAM++, cosine with
    the enrollment centroid >= VOICE_THRESHOLD = 0.25). This blocks other people talking (T3) at a cost
    of ~28 ms.
  - Text (Whisper) stays off: tiny and base almost never write "luna" for "ei luna", and
    large-v3-turbo also writes "Luna" for the user's "ei lona" (see RESULTS.md).

Use as a library (sherpa-onnx venv interpreter):
    v = Verifier()                            # loads the voice model and the enrollment
    ok, info = v.confirm(audio_int16, score)  # score = detector peak; info: {"voice": 0.71, ...}
Command line:
    python -I -X utf8 verify.py enroll           # writes data/enrollment_<voice>.npy
    python -I -X utf8 verify.py file.wav [...]   # judges each file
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

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
DATA = HERE / "data"
RATE = 16000

VOICES = {
    "campp": MODELS / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    "resnet": MODELS / "wespeaker_en_voxceleb_resnet34_LM.onnx",
}
WHISPERS = {
    t: tuple(MODELS / f"sherpa-onnx-whisper-{t}" / f"{t}-{p}" for p in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"))
    for t in ("tiny", "base")
}
# Default cut-offs (tuned in evaluate.py; see RESULTS.md)
DEFAULT_VOICE, DEFAULT_WHISPER = "campp", "base"
DETECTOR_THRESHOLD, ACCEPT_DIRECT, VOICE_THRESHOLD = 0.3, 0.4, 0.25
ACCEPTED = {"luna"}


def read_wav(p) -> np.ndarray:
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def normalize(text: str) -> list[str]:
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-z]+", t)


def text_ok(text: str) -> bool:
    return any(p in ACCEPTED for p in normalize(text))


class Voice:
    def __init__(self, name: str = DEFAULT_VOICE, threads: int = 1):
        self.name = name
        self.ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(VOICES[name]), num_threads=threads))
        enr = DATA / f"enrollment_{name}.npy"
        self.center = np.load(enr) if enr.exists() else None

    def embedding(self, audio: np.ndarray) -> np.ndarray:
        s = self.ext.create_stream()
        s.accept_waveform(RATE, audio.astype(np.float32) / 32768)
        s.input_finished()
        e = np.array(self.ext.compute(s), np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def similarity(self, audio: np.ndarray) -> float:
        return float(self.embedding(audio) @ self.center)

    def enroll(self, files) -> np.ndarray:
        es = np.stack([self.embedding(read_wav(a)) for a in files])
        c = es.mean(axis=0)
        self.center = c / np.linalg.norm(c)
        np.save(DATA / f"enrollment_{self.name}.npy", self.center)
        return es


class Text:
    def __init__(self, name: str = DEFAULT_WHISPER, threads: int = 2):
        enc, dec, tok = WHISPERS[name]
        self.name = name
        self.rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(enc), decoder=str(dec), tokens=str(tok), language="pt", task="transcribe", num_threads=threads)

    def transcribe(self, audio: np.ndarray) -> str:
        s = self.rec.create_stream()
        s.accept_waveform(RATE, audio.astype(np.float32) / 32768)
        self.rec.decode_stream(s)
        return s.result.text.strip()


class Verifier:
    def __init__(self, voice: str = DEFAULT_VOICE, accept_direct: float = ACCEPT_DIRECT,
                 voice_threshold: float = VOICE_THRESHOLD, whisper: str | None = None):
        self.voice, self.accept_direct, self.voice_threshold = Voice(voice), accept_direct, voice_threshold
        self.text = Text(whisper) if whisper else None  # optional, for experiments only
        assert self.voice.center is not None, "run 'verify.py enroll' first"

    def confirm(self, audio: np.ndarray, score: float = 0.0) -> tuple[bool, dict]:
        if score >= self.accept_direct:
            return True, {"score": score, "direct": True}
        t0 = time.perf_counter()
        sim = self.voice.similarity(audio)
        info = {"score": score, "voice": round(sim, 3), "ms_voice": round((time.perf_counter() - t0) * 1e3)}
        ok = sim >= self.voice_threshold
        if ok and self.text is not None:
            info["text"] = self.text.transcribe(audio)
            ok = text_ok(info["text"])
        return ok, info


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["enroll"]:
        files = sorted((DATA / "enrollment").glob("*.wav"))
        for name in VOICES:
            es = Voice(name).enroll(files)
            sims = es @ (es.mean(0) / np.linalg.norm(es.mean(0)))
            print(f"{name}: {len(files)} utterances, similarity to the center: min {sims.min():.2f}, median {np.median(sims):.2f}")
        return
    v = Verifier()
    for a in sys.argv[1:]:
        ok, info = v.confirm(read_wav(a))  # no score: always checks the voice
        print(f"{'ACCEPT' if ok else 'REJECT'}  {a}  {info}")


if __name__ == "__main__":
    main()
