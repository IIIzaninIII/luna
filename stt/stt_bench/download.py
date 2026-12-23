"""Downloads the candidate weights into models/, at the root of the repository, each one pinned to a revision: about
12.6 GB, or 7.8 GB for the CPU candidates alone. What is already there (install.ps1 puts Cohere there) stays.

Usage: uv run python download.py [candidate ...]
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
MODELS = ROOT.parents[1] / "models"

PARAKEET_RS = ("altunenes/parakeet-rs", "6dc29320cd91b7f89552bd27cf2042faebc65f70")

# candidate -> (repository, revision, folder inside the repository, files)
CANDIDATES = {
    "cohere-nano-int8": (
        *PARAKEET_RS,
        "cohere-transcribe-2.0-nano",
        [
            "encoder_model_quantized.onnx",
            "encoder_model_quantized.onnx.data",
            "decoder_model_merged_quantized.onnx",
            "decoder_model_merged_quantized.onnx.data",
            "tokenizer.json",
        ],
    ),
    "parakeet-v3-int8": (
        "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "2b137ccbd5ba5421c1e1391a227af0ab94a9beb5",
        "",
        ["encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "vocab.txt", "config.json", "README.md"],
    ),
    "parakeet-ptbr-int8": (
        "alefiury/parakeet-tdt-0.6b-v3-ptBR-TAGARELA-onnx",
        "6235416f71c11eeaf81c534c9a78b1ebd38ecdb9",
        "",
        ["encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "vocab.txt", "config.json", "README.md"],
    ),
    "nemotron-3.5": (
        *PARAKEET_RS,
        "nemotron-3.5-asr-streaming-0.6b-onnx",
        ["encoder.onnx", "encoder.onnx.data", "decoder_joint.onnx", "tokenizer.model", "config.json"],
    ),
    "cohere-2b-int8": (
        *PARAKEET_RS,
        "cohere-transcribe-2.0",
        [
            "encoder_model_quantized.onnx",
            "encoder_model_quantized.onnx.data",
            "decoder_model_merged_quantized.onnx",
            "decoder_model_merged_quantized.onnx.data",
            "tokenizer.json",
        ],
    ),
    "whisper-turbo": (
        "dropbox-dash/faster-whisper-large-v3-turbo",
        "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        "",
        ["model.bin", "config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "README.md"],
    ),
    "whisper-large-v3": (
        "Systran/faster-whisper-large-v3",
        "edaa852ec7e145841d8ffdb056a99866b5f0a478",
        "",
        ["model.bin", "config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "README.md"],
    ),
}


def download(name: str) -> Path:
    repo, revision, folder, files = CANDIDATES[name]
    target = MODELS / name
    if all((target / f).is_file() for f in files):
        print(f"{name}: already here", flush=True)
        return target
    prefix = f"{folder}/" if folder else ""
    staging = MODELS / f".{name}"
    snapshot_download(
        repo,
        revision=revision,
        allow_patterns=[prefix + f for f in files],
        local_dir=staging,
        token=False,
    )
    target.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.move(staging / folder / f, target / f)  # a missing file fails here
    shutil.rmtree(staging)
    size = sum((target / f).stat().st_size for f in files) / 1e6
    print(f"{name}: {size:.0f} MB from {repo}@{revision[:10]}", flush=True)
    return target


def main() -> None:
    names = sys.argv[1:] or list(CANDIDATES)
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown:
        sys.exit(f"unknown candidate: {', '.join(unknown)} (known: {', '.join(CANDIDATES)})")
    for name in names:
        download(name)


if __name__ == "__main__":
    main()
