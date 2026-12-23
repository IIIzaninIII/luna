"""Writes the license notices of the Rust crates that are linked into luna_engine.exe, for the release package.

    python scripts/crate_licenses.py OUT.txt [--offline]

cargo tree says which crates go into the program (cargo metadata alone also lists some that it does not use), and
cargo metadata where their files are. A crate with no license file stops this with an error, unless it is in NO_TEXT.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "engine"
TARGET = "x86_64-pc-windows-msvc"
LICENSE = re.compile(r"(licen[cs]e|copying|copyright|notice|unlicense)([-_.].*)?", re.IGNORECASE)

# Crates published without the text of their license, looked at one by one: "name version" -> what to write
NO_TEXT = {
    "dasp_sample 0.11.0": "By mitchmindtree and the contributors of https://github.com/rustaudio/sample. MIT or"
    " Apache-2.0; used here under Apache-2.0, whose text is in LICENSE, in this package.",
}


def cargo(*args: str) -> str:
    return subprocess.run(["cargo", *args], cwd=ENGINE, check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout


def linked(tree: str) -> set[tuple[str, str]]:
    """(name, version) of each line of `cargo tree --prefix none --format {p}`."""
    return {(name, version[1:]) for name, version, *_ in (line.split() for line in tree.splitlines() if line.strip())}


def texts(folder: Path) -> list[str]:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and LICENSE.fullmatch(p.name) and p.suffix != ".rs")
    found = (p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip("\n") for p in files)
    return [text for text in found if text.strip()]


def notices(packages: list[dict], no_text: dict[str, str]) -> str:
    """The list of the crates, and then each different text once, with the crates that have it."""
    crates, by_text, missing = [], {}, []
    for p in sorted(packages, key=lambda p: (p["name"], p["version"])):
        crate = f"{p['name']} {p['version']}"
        crates.append(f"- {crate}: {p['license'] or 'see below'} (https://crates.io/crates/{p['name']})")
        found = texts(Path(p["manifest_path"]).parent)
        if not found and crate in no_text:
            found = [no_text[crate]]
        if not found:
            missing.append(crate)
        for text in found:
            by_text.setdefault(text, []).append(crate)
    if missing:
        raise SystemExit(f"no license text in: {', '.join(missing)}. See what each one asks for and add it to NO_TEXT")
    head = "luna_engine.exe contains these Rust crates. Where a license is a choice (OR), all its texts are here.\n"
    parts = [f"{'=' * 80}\n{', '.join(dict.fromkeys(names))}\n{'=' * 80}\n\n{text}\n" for text, names in by_text.items()]
    return "\n".join([head, "\n".join(crates) + "\n", *parts])


def main() -> None:
    args = sys.argv[1:]
    offline = ["--offline"] if "--offline" in args else []
    out = [a for a in args if a != "--offline"]
    if len(out) != 1 or out[0].startswith("-"):
        raise SystemExit(__doc__)
    tree = cargo("tree", "--locked", *offline, "--edges", "normal,no-proc-macro", "--target", TARGET, "--prefix", "none",
                 "--format", "{p}")
    data = json.loads(cargo("metadata", "--locked", *offline, "--format-version", "1", "--filter-platform", TARGET))
    wanted = linked(tree)
    packages = [p for p in data["packages"] if (p["name"], p["version"]) in wanted]
    if len(packages) != len(wanted):
        raise SystemExit("cargo tree and cargo metadata do not agree on the crates")
    others = [p for p in packages if p["source"]]  # without one, it is a folder of this repository
    Path(out[0]).write_text(notices(others, NO_TEXT), encoding="utf-8", newline="\n")
    print(f"{len(others)} crates in {out[0]}")


if __name__ == "__main__":
    main()
