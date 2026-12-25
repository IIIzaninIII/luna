"""Writes the license notices of the Rust crates that are linked into Luna.exe, luna_brain.exe and
luna_engine.exe, for the release package.

    python scripts/crate_licenses.py OUT.txt [--offline]

cargo tree says which crates go into the program (cargo metadata alone also lists some that it does not use), and
cargo metadata where their files are. A crate with no license file stops this with an error, unless it is in NO_TEXT.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = ("--package", "luna_engine", "--package", "luna_brain", "--package", "luna")
TARGET = "x86_64-pc-windows-msvc"
LICENSE = re.compile(r"(licen[cs]e|copying|copyright|notice|unlicense)([-_.].*)?", re.IGNORECASE)

APACHE = "MIT or Apache-2.0; used here under Apache-2.0, whose text is in LICENSE, in this package."
EGUI = f"By Emil Ernerfeldt and the contributors of https://github.com/emilk/egui. {APACHE}"
ACCESSKIT = f"By the AccessKit authors, https://github.com/AccessKit/accesskit. {APACHE}"
CHROMIUM = """Some of its files derive from Chromium:

Copyright 2018, 2021 The Chromium Authors. All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

   * Redistributions of source code must retain the above copyright notice, this list of conditions and the following
disclaimer.
   * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
disclaimer in the documentation and/or other materials provided with the distribution.
   * Neither the name of Google LLC nor the names of its contributors may be used to endorse or promote products derived
from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE."""

# Crates published without the text of their license, looked at one by one: "name version" -> what to write
NO_TEXT = {
    "dasp_sample 0.11.0": "By mitchmindtree and the contributors of https://github.com/rustaudio/sample. MIT or"
    " Apache-2.0; used here under Apache-2.0, whose text is in LICENSE, in this package.",
    # the window of Luna.exe
    "accesskit 0.25.2": ACCESSKIT,
    "accesskit_consumer 0.39.3": f"{ACCESSKIT}\n\n{CHROMIUM}",
    "accesskit_windows 0.35.3": ACCESSKIT,
    "accesskit_winit 0.34.3": f"By the AccessKit authors, https://github.com/AccessKit/accesskit. Apache-2.0, whose text is in"
    " LICENSE, in this package.",
    "clipboard-win 5.5.0": "By Douman, https://github.com/DoumanAsh/clipboard-win. Boost Software License 1.0, which does not"
    " ask for its text to come with a compiled program.",
    **{f"{crate} 0.38.1": EGUI for crate in ("ecolor", "eframe", "egui", "egui-winit", "egui_glow", "emath", "epaint")},
    "profiling 1.0.18": f"By Philip Degarmo, https://github.com/aclysma/profiling. {APACHE}",
}


def cargo(*args: str) -> str:
    return subprocess.run(["cargo", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout


def linked(tree: str) -> set[tuple[str, str]]:
    """(name, version) of each line of `cargo tree --prefix none --format {p}`."""
    return {(name, version[1:]) for name, version, *_ in (line.split() for line in tree.splitlines() if line.strip())}


def texts(folder: Path) -> list[str]:
    # fonts/*.txt: the licenses of the fonts in epaint_default_fonts
    named = (p for p in folder.rglob("*") if LICENSE.fullmatch(p.name) or (p.parent.name, p.suffix) == ("fonts", ".txt"))
    files = sorted(p for p in named if p.is_file() and p.suffix != ".rs")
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
    head = "Luna.exe and luna_engine.exe contain these Rust crates. Where a license is a choice (OR), all its texts are here.\n"
    parts = [f"{'=' * 80}\n{', '.join(dict.fromkeys(names))}\n{'=' * 80}\n\n{text}\n" for text, names in by_text.items()]
    return "\n".join([head, "\n".join(crates) + "\n", *parts])


def main() -> None:
    args = sys.argv[1:]
    offline = ["--offline"] if "--offline" in args else []
    out = [a for a in args if a != "--offline"]
    if len(out) != 1 or out[0].startswith("-"):
        raise SystemExit(__doc__)
    tree = cargo("tree", "--locked", *offline, *PROGRAMS, "--edges", "normal,no-proc-macro", "--target", TARGET, "--prefix", "none",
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
