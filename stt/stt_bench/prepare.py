"""Builds the test clips in data/ (never in git): commands with and without noise, no-speech clips, public sets.

Usage: uv run python prepare.py        (paths come from paths.toml, see paths.example.toml)

Commands: luna_vad cuts each clean recording as it does after "ei luna"; the same cut is then mixed with
noise at 10 and 5 dB. So every candidate hears the audio the assistant would hand over, and a VAD mistake
in noise never counts as an STT mistake.

The lists (data/*.jsonl) name each clip relative to data/, so the folder can be moved. The new clips are built in
data.new, which takes the place of data/ only at the end, when it is whole.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tomllib
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from normalize import mark

ROOT = Path(__file__).resolve().parent
DATA, NEW, OLD, LOCK = ROOT / "data", ROOT / "data.new", ROOT / "data.old", ROOT / "data.lock"
ORT = ROOT / ".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
SR = 16_000
SEED = 20261221
SNRS = (10, 5)
N_SILENCE, N_COMMON_VOICE, N_MLS = 100, 200, 60
PUBLIC = {"common_voice": "sentence", "mls": "transcript"}  # set -> its column with the text


def rng(*key) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(":".join(map(str, (SEED, *key))).encode()))


def read(source) -> np.ndarray:
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SR:
        g = np.gcd(rate, SR)
        audio = resample_poly(audio, SR // g, rate // g).astype(np.float32)
    return audio


def write(name: str, audio: np.ndarray) -> str:
    """Writes a clip of the new data/ and returns its name there, for the list."""
    path = NEW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1, 32767 / 32768), SR, subtype="PCM_16")
    return name


def speech_rms(audio: np.ndarray) -> float:
    """Level of the speech itself: 20 ms frames within 30 dB of the loudest, so pauses do not count."""
    frames = audio[: len(audio) // 320 * 320].reshape(-1, 320)
    power = (frames.astype(np.float64) ** 2).mean(axis=1)
    return float(np.sqrt(power[power > power.max() / 1000].mean()))


def noise_files(folders: list[str]) -> list[Path]:
    files = {f: [p for p in Path(f).rglob("*") if p.suffix.lower() in {".flac", ".wav"}] for f in folders}
    if empty := [f for f, found in files.items() if not found]:
        raise SystemExit(f"no noise files in {', '.join(empty)}")
    return sorted(p for found in files.values() for p in found)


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


def recordings(paths: dict) -> list[tuple[str, Path, dict]]:
    """The id and the WAV of each recording, and what is known of it: sentence, kind and reference."""
    spoken, items = dict(paths.get("spoken", {})), []
    for round_, folder in enumerate(map(Path, paths["recordings"]), 1):
        manifest = json.loads((folder / "manifesto.json").read_text(encoding="utf-8"))
        for key, m in sorted(manifest.items()):
            id_ = f"r{round_}_{key}"
            ref = "|".join([mark(m["texto"]), *spoken.pop(id_, [])])
            items.append((id_, folder / f"{key}.wav", {"sentence": key, "kind": m["tipo"], "ref": ref}))
    if spoken:
        raise SystemExit(f"[spoken] has unknown recordings: {', '.join(spoken)}")
    return items


def commands(tool: Path, items: list[tuple[str, Path, dict]], noises: dict[str, list[Path]]) -> list[dict]:
    with ThreadPoolExecutor(6) as pool:
        cuts = list(pool.map(lambda item: vad_cut(tool, item[1]), items))
    rows = []
    for (id_, wav, known), (start, end, event) in zip(items, cuts):
        speech = read(wav)[int(start * SR) : int(end * SR)]
        base = {**known, "decided_s": event["decisao_s"], "speech_end_s": end, "reason": event["motivo"]}
        clips = {"clean": speech}
        for name, files in noises.items():
            for snr in SNRS:
                piece = noise_piece(files, len(speech), rng("mix", id_, name, snr))
                clips[f"{name}_{snr}"] = mix(speech, piece, snr)
        for condition, audio in clips.items():
            file = write(f"commands/{condition}/{id_}.wav", audio)
            rows.append({"id": f"{condition}/{id_}", "wav": file, "condition": condition, **base})
    return rows


def silence(noises: dict[str, list[Path]]) -> list[dict]:
    rows = []
    for i in range(N_SILENCE):
        name = list(noises)[i % len(noises)]
        gen = rng("silence", i)
        audio = noise_piece(noises[name], int(gen.uniform(1, 3) * SR), gen)
        level = 10 ** (gen.uniform(-45, -25) / 20)  # quiet room to loud TV, dBFS
        audio = audio * level / np.sqrt((audio**2).mean())
        file = write(f"silence/{i:03d}_{name}.wav", audio)
        rows.append({"id": f"silence/{i:03d}", "wav": file, "condition": name, "ref": ""})
    return rows


def public(set_: str, parquet: str, n: int, keep=lambda row: True) -> list[dict]:
    table = pq.read_table(parquet)
    names = [c for c in table.column_names if c != "audio"]
    meta = table.select(names).to_pylist()
    chosen = [i for i in rng(set_).permutation(len(meta)) if keep(meta[i])][:n]
    rows = []
    for k, i in enumerate(sorted(chosen)):
        file = write(f"{set_}/{k:03d}.wav", read(io.BytesIO(table["audio"][int(i)].as_py()["bytes"])))
        rows.append({"id": f"{set_}/{k:03d}", "wav": file, "condition": set_, "ref": meta[i][PUBLIC[set_]]})
    return rows


def build(tool: Path, items: list[tuple[str, Path, dict]], noises: dict[str, list[Path]], extra: dict) -> None:
    sets = {"commands": commands(tool, items, noises), "silence": silence(noises)}
    if "common_voice" in extra:
        sets["common_voice"] = public(
            "common_voice", extra["common_voice"], N_COMMON_VOICE,
            keep=lambda r: "portugal" not in f"{r.get('variant')} {r.get('accent')}".lower(),
        )
    if "mls" in extra:
        sets["mls"] = public("mls", extra["mls"], N_MLS)
    for name, rows in sets.items():
        with open(NEW / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows)} clips")


@contextmanager
def alone():
    """Two runs at the same time would delete each other's clips. The lock goes away with the process, even a killed one."""
    try:
        lock = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_TEMPORARY)
    except FileExistsError:
        raise SystemExit("another prepare.py is at work; if there is none, delete data.lock") from None
    try:
        yield
    finally:
        os.close(lock)


def swap() -> None:
    """data.new takes the place of data/."""
    try:
        if DATA.exists():
            shutil.rmtree(OLD, ignore_errors=True)
            DATA.rename(OLD)
        NEW.rename(DATA)
    except OSError as e:  # Windows does not rename a folder while a file in it is open
        if OLD.exists() and not DATA.exists():
            OLD.rename(DATA)
        raise SystemExit(f"data/ stays as it was; is a file in it open? {e}")
    shutil.rmtree(OLD, ignore_errors=True)


def main() -> None:
    config = ROOT / "paths.toml"
    if not config.exists():
        raise SystemExit("copy paths.example.toml to paths.toml first")
    paths = tomllib.loads(config.read_text(encoding="utf-8"))
    # Everything it needs is checked here, before the work starts
    noises = {name: noise_files(folders) for name, folders in paths["noise"].items()}
    tool, items, extra = (ROOT / paths["tools"]["luna_vad"]).resolve(), recordings(paths), paths.get("public", {})
    needed = [tool, ORT, *(wav for _, wav, _ in items), *map(Path, extra.values())]
    if missing := [str(p) for p in needed if not p.is_file()]:
        raise SystemExit(f"missing: {', '.join(missing)}")
    for set_, text in PUBLIC.items():
        if set_ in extra and not {"audio", text} <= set(pq.read_schema(extra[set_]).names):
            raise SystemExit(f"{extra[set_]} should have the columns audio and {text}")
    with alone():
        if NEW.exists():  # left by a run that was killed
            shutil.rmtree(NEW)
        try:
            build(tool, items, noises, extra)
            swap()
        finally:
            shutil.rmtree(NEW, ignore_errors=True)


if __name__ == "__main__":
    main()
