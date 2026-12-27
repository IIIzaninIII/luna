"""Of what `luna_brain --learn learn_cases.jsonl` would keep: how much is right, and what was missed.

    uv run python score_learn.py out/learn-1.jsonl
"""

import json
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent


def plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " " + "".join(c if c.isalnum() else " " for c in text) + " "


def is_it(fact: dict, wanted: dict) -> bool:
    """Each word, in any of its forms, and the end and the correction, if there has to be one."""
    text, old = plain(fact["text"]), plain(fact["replaces"])
    has = all(any(" " + w in text for w in words.split("|")) for words in wanted["has"])
    replaces = all(w in old for w in wanted.get("replaces", [])) and not (wanted.get("adds") and fact["replaces"])
    return has and replaces and fact["until"] == wanted.get("until", fact["until"])


def main() -> int:
    cases = {c["id"]: c for c in map(json.loads, (HERE / "learn_cases.jsonl").read_text("utf-8").splitlines())}
    lines = [json.loads(line) for line in Path(sys.argv[1]).read_text("utf-8").splitlines()]
    good = bad = found = wanted = errors = 0
    for line in lines:
        case = cases[line["id"]]
        kept, keep = line.get("kept", []), case["keep"]
        wrong = [f["text"] for f in kept if not any(is_it(f, w) for w in keep + case["may"])]
        missed = [w["has"] for w in keep if not any(is_it(f, w) for f in kept)]
        good, bad = good + len(kept) - len(wrong), bad + len(wrong)
        found, wanted = found + len(keep) - len(missed), wanted + len(keep)
        errors += "error" in line
        if wrong or missed or "error" in line:
            print(line["id"], "wrong:", wrong, "missed:", missed, line.get("error", ""), json.dumps(kept, ensure_ascii=False))
    seconds = sorted(line["total_s"] for line in lines)
    print(f"{len(lines)} of {len(cases)} conversations, {errors} errors")
    print(f"kept: {good + bad}, right: {good} ({100 * good / max(good + bad, 1):.1f}%)")
    print(f"found: {found} of {wanted} ({100 * found / max(wanted, 1):.1f}%)")
    print(f"seconds: median {seconds[len(seconds) // 2]:.2f}, most {seconds[-1]:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
