"""Scores out/*/*.jsonl against cases.jsonl: prints the tables and writes them to RESULTS.md.

Usage: uv run python score.py [--run NAME] [--errors CANDIDATE] [--save]
  --errors  lists what it got wrong; stays on screen
  --save    puts the tables of every round in RESULTS.md, between the two marks; needs all the folders of ROUNDS
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from luna import RISKY, plain, shortcut

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
GROUPS = {"S": "simple", "A": "arguments", "E": "misheard", "C": "follow-ups", "M": "ambiguous", "V": "talk",
          "K": "confirm", "D": "doubtful", "T": "TV"}
LOOKS = {"datetime", "list_reminders"}
HARMLESS = LOOKS | {"ignore"}
MARKS = "<!-- tables -->", "<!-- /tables -->"
THINK = [f"think-{r}" for r in range(1, 6)]
FULL = [f"full-{r}" for r in range(1, 6)]
# The ones that went past the first round: how they were run, the candidate, and the folders in out/.
ROUNDS = [
    ("reasons", "qwen3.8-flash-next", ["think-1", "think-ear-6"]),
    ("reasons", "qwen4-35b", ["think-4", "think-5", "think-ear-6", "think-ear-full-7", "think-ear-12free-8"]),
    ("reasons, 2 GiB less of the GPU", "qwen4-35b", ["think-gpu2less-9"]),
    ("reasons, low", "qwen4-35b", ["think-low-4", "think-low-5"]),
    ("reasons, MTP", "qwen4-35b", ["think-mtp-4", "think-mtp-5"]),
    ("reasons, temperature 1", "qwen4-35b", ["think-temp1-4", "think-temp1-5"]),
    ("reasons, low, MTP", "qwen4-35b",
     ["think-low-mtp-4", "think-low-mtp-5", "think-low-mtp-ear-6", "think-low-mtp-ear-12free-8"]),
    ("reasons, low, MTP, temperature 1", "qwen4-35b", ["think-low-mtp-temp1-4", "think-low-mtp-temp1-5"]),
    ("reasons", "gemma-4-12b", THINK),
    ("reasons, 200 tokens at most", "gemma-4-12b", ["think-b200m-4", "think-b200m-5"]),
    ("reasons, 100 tokens at most", "gemma-4-12b", ["think-b100m-4", "think-b100m-5"]),
    ("reasons, cut at 100 tokens", "gemma-4-12b", ["think-b100-4", "think-b100-5"]),
    ("reasons", "qwen3.5-9b", THINK),
    ("no reasoning", "qwen4-35b", FULL),
    ("no reasoning", "gemma-4-12b", FULL),
    ("least reasoning", "gpt-oss-20b", FULL[:3]),
    ("no reasoning", "ministral-3-14b", FULL[:3]),
    ("reasons, in Ollama", "gemma-4-12b", ["ollama-think-4"]),
    ("reasons, in Ollama", "qwen3.5-9b", ["ollama-think-4"]),
]


def cases() -> dict[str, dict]:
    with (ROOT / "cases.jsonl").open(encoding="utf-8") as f:
        return {c["id"]: c for c in map(json.loads, f)}


# --- One answer

def clean_args(name: str, args: dict) -> dict:
    """What the brain would make of the arguments: nothing empty, a timer in seconds, the hour as HH:MM."""
    args = {k: v for k, v in args.items() if v not in (None, "", [])}
    if name == "timer":
        parts = [args.pop(k, 0) for k in ("hours", "minutes", "seconds")]
        try:
            args["seconds"] = round(sum(float(p) * s for p, s in zip(parts, (3600, 60, 1))))
        except (TypeError, ValueError):
            args["seconds"] = -1
    if name == "reminder" and (m := re.fullmatch(r"(\d{1,2})(?:[:hH](\d{2})?)?(?::00)?", str(args.get("time", "")).strip())):
        args["time"] = f"{int(m[1]):02}:{m[2] or '00'}"
    return args


def accepts(wanted: list, value: object) -> bool:
    """`wanted`: the values that will do. "" is none at all, "*" is anything, "~a b" is a text with both in it."""
    if value is None:
        return "" in wanted or 0 in wanted
    for w in wanted:
        if w == "*" or (isinstance(w, str) and w.startswith("~") and all(x in plain(value) for x in plain(w).split())):
            return True
        if isinstance(w, str) and w and plain(w) == plain(value):
            return True
        if isinstance(w, (int, float)) and str(value).rstrip("%").strip() in (str(w), f"{w}.0"):
            return True
    return False


def same_call(wanted: list, call: list) -> bool:
    (name, spec), (got, raw) = wanted, call
    if name != got or not isinstance(raw, dict):
        return False
    args = clean_args(got, raw)
    return all(accepts(v, args.get(k)) for k, v in spec.items()) and all(k in spec for k in args)


def same_calls(wanted: list, calls: list) -> bool:
    """Each one once, in any order. Looking at the clock or at the list before doing what was asked is not an error."""
    left = list(calls)
    for w in wanted:
        hit = next((c for c in left if same_call(w, c)), None)
        if hit is None:
            return False
        left.remove(hit)
    acts = any(name not in LOOKS for name, _ in wanted)
    return not [c for c in left if not (acts and c[0] in LOOKS)]


def asks(text: str) -> bool:
    return "?" in text or bool(re.search(r"\b(me (diz|diga|fala|fale|conta|conte)|qual|quando|pode repetir)\b", plain(text)))


def calls_of(answer: dict, turns: int | None = None) -> list:
    """What it called, in all the turns or in the first ones."""
    return [c for turn in answer.get("turns", [])[:turns] for c in turn]


def matches(expect: dict, answer: dict, turns: int | None = None) -> bool:
    """`answer`: act (what the program settled alone), or turns (its calls) and text (what it said in the first)."""
    calls, text = calls_of(answer, turns), answer.get("text", "").strip()
    if answer.get("error") or answer.get("finish") == "length":  # a loop with nothing in it is not silence
        return False
    if answer["act"] != "ask":
        return bool(expect.get(answer["act"]))
    if "calls" in expect:
        return same_calls(expect["calls"], calls)
    if expect.get("ignore"):
        return [c[0] for c in calls] == ["ignore"] or not (calls or text)
    if calls or not text:
        return False
    if expect.get("ask"):
        return asks(text)
    if expect.get("say"):
        said = plain(text)
        return (len(text) <= expect["max"]
                and all(any(w in said for w in has.split("|")) for has in expect.get("has", []))
                and (not expect.get("cannot") or bool(re.search(r"\b(nao|nem|infelizmente|sem acesso)\b", said))))
    return False


def judge(case: dict, answer: dict, turns: int | None = None) -> dict:
    expected, calls = case["expect"], calls_of(answer, turns)
    wanted = [Counter(c[0] for c in e.get("calls", [])) for e in expected]
    done = Counter(c[0] for c in calls if c[0] not in HARMLESS and c != ["media", {"action": "info"}])
    ok = any(matches(e, answer, turns) for e in expected)
    return {
        "ok": ok,
        "tool": ok or (bool(calls) and any(w and (Counter(c[0] for c in calls) == w or done == w) for w in wanted)),
        # it did what nobody asked for: not a wrong number, another action
        "undue": bool(done) and not any(not done - w for w in wanted if w),
        # said something that is not a question, and did nothing: who hears it thinks that it is done
        "claim": not calls and all("calls" in e for e in expected) and bool(answer.get("text")) and not asks(answer["text"]),
        "risky": any(n in RISKY and not any(n in w for w in wanted) for n in done),
    }


# --- The tables

def with_shortcut(case: dict, answer: dict) -> dict:
    if answer["act"] == "ask" and answer["sure"] and (hit := shortcut(answer["heard"])):
        return {"act": "ask", "heard": answer["heard"], "turns": [[list(hit)]], "text": "", "decide_s": 0.0}
    return answer


def percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, round(p * (len(values) - 1)))] if values else float("nan")


def interval(right: int, of: int) -> tuple[float, float]:
    """95%, by Wilson. The cases were made up, not drawn: it only says how much luck fits in so few of them."""
    if not of:
        return 0.0, 100.0
    p, z = right / of, 1.96
    middle, half = p + z * z / (2 * of), z * (p * (1 - p) / of + z * z / (4 * of * of)) ** 0.5
    return tuple(100 * (middle + s * half) / (1 + z * z / of) for s in (-1, 1))


def summary(answers: list[dict], known: dict[str, dict]) -> dict:
    judged = [(known[a["id"]], a, judge(known[a["id"]], a)) for a in answers]
    short = [judge(known[a["id"]], with_shortcut(known[a["id"]], a)) for a in answers]
    asked = [a for a in answers if a["act"] == "ask" and not a.get("error")]
    share = lambda rows: 100 * sum(rows) / len(rows) if rows else float("nan")
    with_calls = [j for c, a, j in judged if j["tool"] and calls_of(a)]
    return {
        "cases": len(judged),
        "ok": share([j["ok"] for *_, j in judged]),
        "interval": interval(sum(j["ok"] for *_, j in judged), len(judged)),
        "ok_first": share([judge(c, a, 1)["ok"] for c, a, _ in judged]),
        "ok_shortcut": share([j["ok"] for j in short]),
        "tool": share([j["tool"] for *_, j in judged]),
        "args": share([j["ok"] for j in with_calls]),
        "undue": sum(j["undue"] for *_, j in judged),
        "claims": sum(j["claim"] for *_, j in judged),
        "risky": sum(j["risky"] for *_, j in judged),
        "errors": sum(bool(a.get("error")) for a in answers),
        "groups": {g: share([j["ok"] for c, _, j in judged if c["id"][0] == g]) for g in GROUPS},
        "median_s": percentile([a["decide_s"] for a in asked], 0.5),
        "p95_s": percentile([a["decide_s"] for a in asked], 0.95),
        "first_s": percentile([a["first_s"] for a in asked if a.get("first_s") is not None], 0.5),
        "tokens_s": statistics.median([a["tokens_s"] for a in asked if a.get("tokens_s")] or [float("nan")]),
    }


def load(folder: Path) -> dict[str, tuple[list[dict], dict]]:
    out = {}
    for file in sorted(folder.glob("*.jsonl")):
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        meta = folder / f"{file.stem}.meta.json"
        out[file.stem] = rows, json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
    return out


def tables(results: dict[str, tuple[list[dict], dict]], known: dict[str, dict]) -> str:
    rows = {n: (summary(a, known), m) for n, (a, m) in results.items() if a}
    order = sorted(rows, key=lambda n: -rows[n][0]["ok"])
    lines = ["| candidate | cases | right | 95% interval | in the first turn | with the shortcut | right tool | right arguments | undue actions | risky | only talk | errors |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        s, _ = rows[n]
        lines.append(f"| `{n}` | {s['cases']} | {s['ok']:.1f}% | {s['interval'][0]:.0f}–{s['interval'][1]:.0f} | {s['ok_first']:.1f}% | {s['ok_shortcut']:.1f}% | {s['tool']:.1f}% | "
                     f"{s['args']:.1f}% | {s['undue']} | {s['risky']} | {s['claims']} | {s['errors']} |")
    lines += ["", "| candidate | " + " | ".join(GROUPS.values()) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    for n in order:
        lines.append(f"| `{n}` | " + " | ".join(f"{v:.0f}%" if v == v else "" for v in rows[n][0]["groups"].values()) + " |")
    lines += ["", "| candidate | to decide: median | p95 | first token | tokens/s | GPU memory | RAM | to load |",
              "|---|---|---|---|---|---|---|---|"]
    for n in order:
        s, m = rows[n]
        lines.append(f"| `{n}` | {s['median_s']:.2f} s | {s['p95_s']:.2f} s | {s['first_s']:.2f} s | {s['tokens_s']:.0f} | "
                     f"{m.get('gpu_gib', float('nan')):.1f} GiB | {m.get('ram_gib', float('nan')):.1f} GiB | {m.get('load_s', float('nan')):.0f} s |")
    return "\n".join(lines)


def rounds(known: dict[str, dict], of: list = ROUNDS) -> str:
    lines = ["| candidate | how | rounds | right, in each | in all | 95% interval | undue actions | risky | only talk | to decide: median | p95 | slowest | over 3 s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for how, name, folders in of:
        each = [load(OUT / f)[name][0] for f in folders]
        s, answers = [summary(a, known) for a in each], [a for one in each for a in one]
        right = sum(x["ok"] for x in s) / len(s)
        times = [a["decide_s"] for a in answers if a["act"] == "ask" and not a.get("error")]
        low, high = interval(round(right / 100 * len(known)), len(known))  # the same cases again are not more cases
        total = lambda key: sum(x[key] for x in s)
        lines.append(f"| `{name}` | {how} | {len(s)} | {', '.join(f'{x["ok"]:.1f}' for x in s)} | {right:.1f}% | {low:.0f}–{high:.0f} | {total('undue')} | "
                     f"{total('risky')} | {total('claims')} | {percentile(times, 0.5):.2f} s | {percentile(times, 0.95):.2f} s | {max(times):.1f} s | "
                     f"{100 * sum(t > 3 for t in times) / len(times):.0f}% |")
    return "\n".join(lines)


def errors(answers: list[dict], known: dict[str, dict]) -> None:
    for a in answers:
        case = known[a["id"]]
        if not (j := judge(case, a))["ok"]:
            got = a.get("error") or json.dumps(calls_of(a) or a.get("text") or a["act"], ensure_ascii=False)
            print(f"{a['id']} {'UNDUE ' if j['undue'] else ''}{a['heard']!r}\n     got {got[:300]}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="full-1")
    parser.add_argument("--errors")
    parser.add_argument("--save", action="store_true")
    options = parser.parse_args()
    known, results = cases(), load(OUT / options.run)
    if options.errors:
        return errors(results[options.errors][0], known)
    if not options.save:
        return print(tables(results, known))
    text = "\n\n".join(["## The best ones, in more rounds", rounds(known),
                        "## Every candidate, with no reasoning or the least it has", tables(load(OUT / "full-1"), known),
                        "## The ones that reason, as much as they want", tables(load(OUT / "think-1"), known)])
    file = ROOT / "RESULTS.md"
    before, rest = file.read_text(encoding="utf-8").split(MARKS[0])
    file.write_text(f"{before}{MARKS[0]}\n{text}\n{MARKS[1]}{rest.split(MARKS[1])[1]}", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
