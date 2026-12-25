"""Runs the cases through the candidates -> out/RUN/CANDIDATE.jsonl, one line per case. The tools are not real:
nothing is opened, played or turned off. What was already answered is not asked again.

Usage: uv run python run.py [--quick] [--round N] [--run NAME] [--think] [--temperature T] [candidate ...] [-- llama-server options]
  --quick   30 cases of every kind, to see if it works -> out/quick-N
  --round   changes the seeds (default 1) -> out/full-N
  --think   lets it reason as much as it does by itself -> out/think-N
  --temperature   0.2 in all the rounds that do not say another one: use it with --run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path

from candidates import CANDIDATES
from luna import RISKY, SYSTEM, TOOLS, answered, hear, messages
from score import OUT, cases, summary
from serve import Server, chat

QUICK = """S01 S05 S08 S18 S23 A01 A09 A14 A18 A24 A26 A30 E02 E05 E09 C02 C04 C09 C12 M03 M08 M09 V05 V15 V17 K01 K07
D06 T04 T09""".split()
STEPS = 3  # a model may cancel in one turn and create in the next
RESULTS = {"datetime": "quarta-feira, 2 de setembro, 14:10", "list_reminders": "1. timer, faltam 12 minutos",
           "media": "ok. Tocando: Aquarela do Bairro"}


def answer(case: dict, ask) -> dict:
    """What Luna would do with the case. `ask` takes the messages and gives what `chat` gives."""
    heard = hear(case["lines"], case.get("follow_up", False))
    out = {"id": case["id"], "act": heard.act, "heard": heard.text, "sure": not (heard.unsure or heard.lost)}
    if heard.act != "ask":
        return out
    talk, turns = messages(case, heard), []
    for step in range(STEPS):
        reply = ask(talk)
        if step == 0:
            out |= {k: reply.get(k) for k in ("first_s", "tokens_s", "tokens", "prompt_n", "cached_n", "finish")}
            out["decide_s"] = reply.get("total_s")
            out["reasoning"] = reply.get("reasoning", "")
        if reply.get("error"):
            return out | {"error": reply["error"], "turns": turns}
        turns.append([])
        for name, raw in reply["calls"]:
            try:
                turns[-1].append([name, json.loads(raw or "{}")])
            except ValueError:
                return out | {"error": f"arguments that are not JSON: {name} {raw[:200]}", "turns": turns}
        text = reply["text"].strip()
        if step == 0:
            out["text"] = text
        out |= {"turns": turns, "last_text": text}
        if not reply["calls"] or any(name == "ignore" for name, _ in reply["calls"]):
            break  # never by looking at the expected answer: Luna will not have it
        waiting = "esperando a confirmação do usuário"
        results = [waiting if n in RISKY else RESULTS.get(n, "ok") for n, _ in reply["calls"]]
        talk = talk + answered(reply["calls"], results, f"s{step}", text)
    return out


def seed(round_: int, case: str) -> int:
    """One for each case. With the same one in all of them, a round is a single draw, repeated 160 times."""
    return zlib.crc32(f"{round_} {case}".encode()) & 0x7FFFFFFF


def asked(known: dict) -> str:
    """Changes with what the models are asked: answers to different questions must not be in the same table."""
    lines = [{k: v for k, v in c.items() if k != "expect"} for c in known.values()]
    return hashlib.sha256(json.dumps([SYSTEM, TOOLS, RESULTS, lines], sort_keys=True).encode()).hexdigest()[:12]


def run(name: str, options: argparse.Namespace, extra: list[str]) -> None:
    candidate, known = CANDIDATES[name], cases()
    file, mark = options.folder / f"{name}.jsonl", options.folder / "asked.txt"
    options.folder.mkdir(parents=True, exist_ok=True)
    if mark.exists() and mark.read_text() != asked(known):
        raise RuntimeError(f"{options.folder} has answers to other instructions or cases: use --run with another name")
    mark.write_text(asked(known))
    done = {json.loads(line)["id"] for line in file.read_text(encoding="utf-8").splitlines()} if file.exists() else set()
    left = [c for i, c in known.items() if i not in done and (not options.quick or i in QUICK)]
    if not left:
        return print(f"{name}: already done", flush=True)
    reasons = candidate.thinks or options.think
    body = {"tools": TOOLS, "tool_choice": "auto", "parallel_tool_calls": True, "temperature": options.temperature, "top_p": 0.95,
            "max_tokens": 3000 if reasons else 400}
    if not options.think:
        body["chat_template_kwargs"] = candidate.quiet
    timeout = 1200 if candidate.slow else 600 if reasons else 180
    with Server(name, options.folder / f"{name}.log", extra) as server:
        print(f"{name}: loaded in {server.meta['load_s']} s", flush=True)
        # the instructions and the tools are read once and stay in the cache, as in a brain that is always open
        warm = chat(body | {"messages": messages({}, hear([{"final": True, "text": "Oi.", "confidence": 1}])), "max_tokens": 8}, 1800)
        server.meta["temperature"] = options.temperature
        server.meta["warm_s"], server.meta["warm_error"] = warm.get("total_s"), warm.get("error")
        start = time.monotonic()
        with file.open("a", encoding="utf-8", newline="\n") as f:
            for case in left:
                body["seed"] = seed(options.round, case["id"])
                got = answer(case, lambda talk: chat(body | {"messages": talk}, timeout))
                f.write(json.dumps(got, ensure_ascii=False) + "\n")
                f.flush()
        server.meta["cases_s"] = round(time.monotonic() - start, 1)
    file.with_suffix(".meta.json").write_text(json.dumps(server.meta, indent=1), encoding="utf-8")
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    s = summary(rows, known)
    print(f"{name}: {s['ok']:.1f}% of {s['cases']}, {s['undue']} undue, {s['errors']} errors, median {s['median_s']:.2f} s, "
          f"{server.meta['cases_s']:.0f} s in all, {server.meta['gpu_gib']} GiB on the GPU, {server.meta['ram_gib']} GiB of RAM", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ours, _, extra = " ".join(sys.argv[1:]).partition(" -- ")
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--run")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("candidates", nargs="*")
    options = parser.parse_args(ours.split())
    kind = "quick" if options.quick else "think" if options.think else "full"
    options.folder = OUT / (options.run or f"{kind}-{options.round}")
    names = options.candidates or list(CANDIDATES)
    if unknown := [n for n in names if n not in CANDIDATES]:
        raise SystemExit(f"unknown: {', '.join(unknown)}; there are: {', '.join(CANDIDATES)}")
    for name in names:
        try:
            run(name, options, extra.split())
        except (RuntimeError, FileNotFoundError) as e:
            print(f"{name}: {e}", flush=True)


if __name__ == "__main__":
    main()
