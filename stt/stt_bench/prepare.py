"""Builds the test clips in data/ (never in git): commands with and without noise, no-speech clips, public sets.

Usage: uv run python prepare.py        (paths come from paths.toml, see paths.example.toml)

Commands: luna_vad cuts each clean recording as it does after "ei luna"; the same cut is then mixed with
noise at 10 and 5 dB. So every candidate hears the audio the assistant would hand over, and a VAD mistake
in noise never counts as an STT mistake.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import tomllib
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from normalize import mark

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ORT = ROOT / ".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
SR = 16_000
SEED = 20261221
SNRS = (10, 5)
N_SILENCE, N_COMMON_VOICE, N_MLS = 100, 200, 60


def rng(*key) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(":".join(map(str, (SEED, *key))).encode()))


def read(source) -> np.ndarray:
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SR:
        g = np.gcd(rate, SR)
        audio = resample_poly(audio, SR // g, rate // g).astype(np.float32)
    return audio


def write(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1, 32767 / 32768), SR, subtype="PCM_16")


def speech_rms(audio: np.ndarray) -> float:
    """Level of the speech itself: 20 ms frames within 30 dB of the loudest, so pauses do not count."""
    frames = audio[: len(audio) // 320 * 320].reshape(-1, 320)
    power = (frames.astype(np.float64) ** 2).mean(axis=1)
    return float(np.sqrt(power[power > power.max() / 1000].mean()))


def noise_files(folders: list[str]) -> list[Path]:
    files = sorted(p for f in folders for p in Path(f).rglob("*") if p.suffix.lower() in {".flac", ".wav"})
    if not files:
        raise SystemExit(f"no noise files in {folders}")
    return files


def noise_piece(files: list[Path], n: int, gen: np.random.Generator) -> np.ndarray:
    for _ in range(50):
        path = files[gen.integers(len(files))]
        info = sf.info(path)
        need = int(np.ceil(n * info.samplerate / SR)) + 1
        if info.frames < need:
            continue
        start = int(gen.integers(info.frames - need + 1))
        with sf.SoundFile(path) as f:
            f.seek(start)
            piece = f.read(need, dtype="float32", always_2d=True)
        buffer = io.BytesIO()
        sf.write(buffer, piece, info.samplerate, format="WAV", subtype="FLOAT")
        buffer.seek(0)
        audio = read(buffer)[:n]
        if len(audio) == n and np.sqrt((audio**2).mean()) > 1e-3:
            return audio
    raise SystemExit("no usable noise segment in 50 tries")


def mix(speech: np.ndarray, noise: np.ndarray, snr: float) -> np.ndarray:
    gain = speech_rms(speech) / np.sqrt((noise.astype(np.float64) ** 2).mean()) / 10 ** (snr / 20)
    out = speech + noise * gain
    return out / max(1.0, np.abs(out).max() / 0.99)


def vad_cut(tool: Path, wav: Path) -> tuple[float, float, dict]:
    done = subprocess.run(
        [str(tool), "--wav", str(wav), "--no-wav", "--ort", str(ORT)], capture_output=True, encoding="utf-8", check=True
    )
    events = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    cuts = [e for e in events if e.get("comando") or e.get("parcial")]
    cuts = [e for e in cuts if e.get("fim_s") is not None and e.get("inicio_s") is not None]
    if not cuts:
        raise SystemExit(f"luna_vad found no command in {wav}")
    return cuts[0]["inicio_s"], cuts[-1]["fim_s"], cuts[-1]


def commands(paths: dict, noises: dict[str, list[Path]]) -> list[dict]:
    tool = (ROOT / paths["tools"]["luna_vad"]).resolve()
    spoken = paths.get("spoken", {})
    items = []
    for round_, folder in enumerate(paths["recordings"], 1):
        manifest = json.loads((Path(folder) / "manifesto.json").read_text(encoding="utf-8"))
        items += [(f"r{round_}_{key}", Path(folder) / f"{key}.wav", key, m) for key, m in sorted(manifest.items())]
    with ThreadPoolExecutor(6) as pool:
        cuts = list(pool.map(lambda item: vad_cut(tool, item[1]), items))
    rows = []
    for (id_, wav, sentence, m), (start, end, event) in zip(items, cuts):
        speech = read(wav)[int(start * SR) : int(end * SR)]
        ref = "|".join([mark(m["texto"]), *spoken.pop(id_, [])])
        base = {"sentence": sentence, "kind": m["tipo"], "ref": ref, "decided_s": event["decisao_s"],
                "speech_end_s": end, "reason": event["motivo"]}
        clips = {"clean": speech}
        for name, files in noises.items():
            for snr in SNRS:
                piece = noise_piece(files, len(speech), rng("mix", id_, name, snr))
                clips[f"{name}_{snr}"] = mix(speech, piece, snr)
        for condition, audio in clips.items():
            path = DATA / "commands" / condition / f"{id_}.wav"
            write(path, audio)
            rows.append({"id": f"{condition}/{id_}", "wav": str(path), "condition": condition, **base})
    if spoken:
        raise SystemExit(f"[spoken] has unknown recordings: {', '.join(spoken)}")
    return rows


def silence(noises: dict[str, list[Path]]) -> list[dict]:
    rows = []
    for i in range(N_SILENCE):
        name = list(noises)[i % len(noises)]
        gen = rng("silence", i)
        audio = noise_piece(noises[name], int(gen.uniform(1, 3) * SR), gen)
        level = 10 ** (gen.uniform(-45, -25) / 20)  # quiet room to loud TV, dBFS
        audio = audio * level / np.sqrt((audio**2).mean())
        path = DATA / "silence" / f"{i:03d}_{name}.wav"
        write(path, audio)
        rows.append({"id": f"silence/{i:03d}", "wav": str(path), "condition": name, "ref": ""})
    return rows


def public(set_: str, parquet: str, text: str, n: int, keep=lambda row: True) -> list[dict]:
    table = pq.read_table(parquet)
    names = [c for c in table.column_names if c != "audio"]
    meta = table.select(names).to_pylist()
    chosen = [i for i in rng(set_).permutation(len(meta)) if keep(meta[i])][:n]
    rows = []
    for k, i in enumerate(sorted(chosen)):
        path = DATA / set_ / f"{k:03d}.wav"
        write(path, read(io.BytesIO(table["audio"][int(i)].as_py()["bytes"])))
        rows.append({"id": f"{set_}/{k:03d}", "wav": str(path), "condition": set_, "ref": meta[i][text]})
    return rows


def main() -> None:
    config = ROOT / "paths.toml"
    if not config.exists():
        raise SystemExit("copy paths.example.toml to paths.toml first")
    paths = tomllib.loads(config.read_text(encoding="utf-8"))
    noises = {name: noise_files(folders) for name, folders in paths["noise"].items()}
    shutil.rmtree(DATA, ignore_errors=True)
    sets = {"commands": commands(paths, noises), "silence": silence(noises)}
    extra = paths.get("public", {})
    if "common_voice" in extra:
        sets["common_voice"] = public(
            "common_voice", extra["common_voice"], "sentence", N_COMMON_VOICE,
            keep=lambda r: "portugal" not in f"{r.get('variant')} {r.get('accent')}".lower(),
        )
    if "mls" in extra:
        sets["mls"] = public("mls", extra["mls"], "transcript", N_MLS)
    for name, rows in sets.items():
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows)} clips")


if __name__ == "__main__":
    main()
