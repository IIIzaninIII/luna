"""Downloads llama.cpp into llama/ and the candidates into models/llm/, at the root of the repository: 248 GB in all.
One file at a time, each one checked; what is already there stays, and what was cut short goes on from there.

Usage: uv run python download.py [candidate ...]     (without names: every one, in order)

To leave some of the internet to the others, write the MB/s in limit.txt, here. It can change during a download; 0 pauses,
and without the file there is no limit.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from candidates import CANDIDATES, MODELS, ROOT

MIN_FREE = 20e9  # bytes left on the disk, whatever happens
BLOCK = 1 << 18
TRIES = 20

LLAMA = "b13695"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}/"
LLAMA_FILES = [  # name, SHA-256 published with the release
    (f"llama-{LLAMA}-bin-win-cuda-13.5-x64.zip", "8f913762fbf66af164027daace7319003333bc7b74be0144a770b9421e74e743"),
    ("cudart-llama-bin-win-cuda-13.5-x64.zip", "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"),
]


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def room_for(size: int, folder: Path) -> bool:
    return shutil.disk_usage(folder).free - size >= MIN_FREE


def limit() -> float | None:
    """Bytes per second."""
    try:
        return max(float((ROOT / "limit.txt").read_text().replace(",", ".")), 0) * 1e6
    except (OSError, ValueError):
        return None


def wait_for(size: int, since: float) -> None:
    """Sleeps what is missing for `size` bytes, asked for at `since`, to be within the limit."""
    while (rate := limit()) == 0:
        time.sleep(2)
    if rate:
        time.sleep(max(size / rate - (time.monotonic() - since), 0))


def fetch(url: str, target: Path, digest: str, size: int | None = None) -> None:
    """Leaves the file in `target`, whole and checked, through `target`.part."""
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    left = (size or 0) - (part.stat().st_size if part.exists() else 0)
    if not room_for(left, target.parent):
        raise SystemExit(f"{target.name}: stopped, less than {MIN_FREE / 1e9:.0f} GB would be left on the disk")
    start = time.monotonic()
    for attempt in range(TRIES):
        have = part.stat().st_size if part.exists() else 0
        if size and have >= size:
            break
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "python", "Range": f"bytes={have}-"})
            with urllib.request.urlopen(request, timeout=60) as r, part.open("ab" if r.status == 206 else "wb") as f:
                since = time.monotonic()
                while block := r.read(BLOCK):
                    f.write(block)
                    wait_for(len(block), since)
                    since = time.monotonic()
            if size is None or part.stat().st_size >= size:
                break
        except (OSError, urllib.error.URLError) as e:
            print(f"{target.name}: {e}; again in 10 s", flush=True)
            time.sleep(10)
    if (found := sha256(part)) != digest:
        part.unlink()
        raise SystemExit(f"{target.name}: wrong SHA-256 ({found}); deleted")
    part.rename(target)
    print(f"{target.name}: {target.stat().st_size / 1e9:.2f} GB in {time.monotonic() - start:.0f} s, checked", flush=True)


def llama() -> None:
    folder = ROOT / "llama"
    if (folder / "llama-server.exe").is_file():
        return
    for name, digest in LLAMA_FILES:
        fetch(LLAMA_URL + name, folder / name, digest)
        with zipfile.ZipFile(folder / name) as z:
            z.extractall(folder)
        (folder / name).unlink()


def main() -> None:
    names = sys.argv[1:] or list(CANDIDATES)
    if unknown := [n for n in names if n not in CANDIDATES]:
        raise SystemExit(f"unknown: {', '.join(unknown)}; there are: {', '.join(CANDIDATES)}")
    llama()
    for name in names:
        c = CANDIDATES[name]
        for path, size, digest in c.files:
            url = f"https://huggingface.co/{c.repo}/resolve/{c.revision}/{path}"
            fetch(url, MODELS / name / Path(path).name, digest, size)
        print(f"{name}: ready", flush=True)


if __name__ == "__main__":
    main()
