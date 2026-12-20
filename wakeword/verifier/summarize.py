"""Phase D, step 3: compares detector + verifier policies over data/evaluation.json.

Each row counts, for one policy, how many events would be accepted in each set. The peak score of the
3 T3 triggers comes from the file maximum (one trigger per file). Writes data/policies.json.

usage (sherpa-onnx interpreter, without -I so the script folder is on the path): python -X utf8 summarize.py
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

from verify import DATA

RES = Path(__file__).resolve().parents[2] / "fontes" / "testes" / "resultados"  # outside this repository
T3_HOURS = 16.38


def has_luna(t):
    t = unicodedata.normalize("NFD", t.lower())
    return "luna" in re.sub(r"[^a-z]", "", "".join(c for c in t if unicodedata.category(c) != "Mn"))


SETS = {
    "held-out: positives (112)": lambda x: x["source"] == "held_out" and x["expected"] == "accept",
    "held-out: TV (17)": lambda x: x["source"] == "held_out" and x["expected"] == "accept" and x.get("session") == "tv",
    "held-out: confusables (43)": lambda x: x["source"] == "held_out" and x["expected"] == "reject",
    "T4 near (20)": lambda x: x["source"] == "t4" and x.get("session") == "perto" and x["expected"] == "accept",
    "T4 TV (20)": lambda x: x["source"] == "t4" and x.get("session") == "tv" and x["expected"] == "accept",
    "T4 confusables (19)": lambda x: x["source"] == "t4" and x["expected"] == "reject",
    "live (21)": lambda x: x["source"] == "live" and x["expected"] == "accept",
    "T3 FA/h": lambda x: x["source"] == "t3",
}

POLICIES = {
    "r1 @0.45 (in use)": lambda x: x["score"] >= 0.45,
    "r1 @0.4": lambda x: x["score"] >= 0.4,
    "r1 @0.3": lambda x: True,
    "@0.3; <0.45 only with voice ≥0.25": lambda x: x["score"] >= 0.45 or x["voice_campp"] >= 0.25,
    "@0.3; <0.4 only with voice ≥0.25 (chosen)": lambda x: x["score"] >= 0.4 or x["voice_campp"] >= 0.25,
    "@0.3; voice ≥0.3 always": lambda x: x["voice_campp"] >= 0.3,
    "@0.3; <0.45 with voice ≥0.25 or large Whisper \"luna\"": lambda x: x["score"] >= 0.45 or x["voice_campp"] >= 0.25 or has_luna(x["txt_large"]),
    "@0.3; <0.45 with voice ≥0.25 and base Whisper \"luna\"": lambda x: x["score"] >= 0.45 or (x["voice_campp"] >= 0.25 and has_luna(x["txt_base"])),
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ev = json.loads((DATA / "evaluation.json").read_text(encoding="utf-8"))
    peaks = {}
    for part in "ab":
        # the external results file keys: resultados = results, arquivo = file, nota = score
        for r in json.loads((RES / f"t3_ei_luna_r1_{part}.json").read_text(encoding="utf-8"))["resultados"]:
            peaks[Path(r["arquivo"]).stem] = r["nota"]["max"]
    for x in ev:
        if x["source"] == "t3":
            x["score"] = peaks[x["file"].split("/")[1].rsplit("_", 1)[0]]
    table = {}
    for name, pol in POLICIES.items():
        row = {}
        for c, f in SETS.items():
            n = sum(1 for x in ev if f(x) and pol(x))
            row[c] = round(n / T3_HOURS, 2) if c == "T3 FA/h" else n
        table[name] = row
    head = list(SETS)
    print("| policy | " + " | ".join(head) + " |")
    print("|---" * (len(head) + 1) + "|")
    for name, row in table.items():
        print(f"| {name} | " + " | ".join(str(row[c]) for c in head) + " |")
    (DATA / "policies.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
