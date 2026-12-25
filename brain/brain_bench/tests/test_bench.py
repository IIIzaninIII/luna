import json

import pytest

import download
import run
import score
from candidates import CANDIDATES
from luna import TOOLS, hear, messages, shortcut
from run import QUICK, answer
from serve import buffers
from score import accepts, asks, cases, interval, judge, summary

KNOWN = cases()


def said(*turns, text="", **more):
    return {"act": "ask", "heard": "", "sure": True, "turns": [list(t) for t in turns], "text": text, **more}


def model(*replies):
    """Answers with these, one per turn, and keeps what it was asked."""
    left, asked = list(replies), []

    def ask(talk):
        asked.append(talk)
        calls, text = left.pop(0)
        return {"calls": [(n, a if isinstance(a, str) else json.dumps(a)) for n, a in calls], "text": text, "total_s": 1.0}

    ask.asked = asked
    return ask


# --- The cases

def test_the_cases_are_whole():
    groups = {g: sum(i[0] == g for i in KNOWN) for g in score.GROUPS}
    assert groups == {"S": 30, "A": 30, "E": 20, "C": 15, "M": 15, "V": 20, "K": 10, "D": 10, "T": 10}
    assert len(QUICK) == len(set(QUICK)) == 30 and set(QUICK) <= set(KNOWN)


def test_the_expected_calls_exist():
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
    for case in KNOWN.values():
        assert case["expect"]
        for name, spec in (c for e in case["expect"] for c in e.get("calls", [])):
            assert set(spec) <= set(tools[name]["properties"]), case["id"]
            for key, values in spec.items():
                if allowed := tools[name]["properties"][key].get("enum"):
                    assert set(values) - {"", "*"} <= set(allowed), case["id"]


def test_the_examples_of_the_instructions_are_not_cases():
    texts = " ".join(x.get("text", "").lower() for c in KNOWN.values() for x in c["lines"])
    assert "25 de dezembro" not in texts and "dia 3" not in texts and "terça" not in texts


# --- What the program settles before the model

def test_hear():
    line = {"final": True, "text": "Abre o Word.", "confidence": 0.9}
    assert (hear([line]).act, hear([line]).unsure) == ("ask", False)
    assert hear([line | {"confidence": 0.8}]).unsure
    assert hear([line | {"doubtful": True}]).act == "repeat"
    assert hear([line | {"doubtful": True}], follow_up=True).act == "ignore"
    assert hear([line | {"final": False}]).act == "drop"
    assert hear([{"final": True, "error": "x"}]).act == "repeat"
    # the lowest confidence of the pieces, the whole text, and no "ei luna" in the middle
    pieces = [line | {"final": False, "confidence": 0.6}, line | {"full_text": "Abre, ei luna, o Word.", "failed_parts": 1}]
    heard = hear(pieces)
    assert (heard.text, heard.unsure, heard.lost) == ("Abre o Word.", True, True)


@pytest.mark.parametrize("text, hit", [
    ("Que horas são?", ("datetime", {"what": "time"})),
    ("Volume em 30%.", ("volume", {"action": "set", "percent": 30})),
    ("Volume em 300.", None),
    ("Abre o Chrome, por favor.", ("open_app", {"name": "Chrome"})),
    ("Abre a porta, Marcos!", None),
    ("Que horas são em Tóquio?", None),
    ("Aumenta o volume e abre o Word.", None),
    ("Desliga o computador.", None),
])
def test_shortcut(text, hit):
    assert shortcut(text) == hit


def test_the_shortcut_never_errs_in_the_cases():
    for case in KNOWN.values():
        heard = hear(case["lines"], case.get("follow_up", False))
        if heard.act == "ask" and not heard.unsure and (hit := shortcut(heard.text)):
            assert judge(case, said([list(hit)]))["ok"], case["id"]


def test_messages():
    talk = messages(KNOWN["A17"], hear(KNOWN["A17"]["lines"]))
    assert [m["role"] for m in talk] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert talk[2]["tool_calls"][0]["id"] == talk[3]["tool_call_id"] and len(talk[3]["tool_call_id"]) == 9
    talk = messages(KNOWN["T09"], hear(KNOWN["T09"]["lines"]))
    assert talk[-1]["content"] == "[agora: tocando música]\n[escuta aberta]\nPula essa também."


# --- The score

def test_accepts():
    assert accepts([30], 30) and accepts([30], "30%") and accepts([30], 30.0) and not accepts([30], 3)
    assert accepts([""], None) and not accepts(["x"], None) and not accepts([""], "x")
    assert accepts(["~aguas de marco"], "Águas de Março, Tom Jobim") and not accepts(["~aguas de marco"], "Março")
    assert accepts(["*"], "x") and not accepts(["*"], None)


def test_a_timer_is_the_same_in_any_unit():
    for args in ({"minutes": 10}, {"seconds": 600}, {"hours": 0, "minutes": 9, "seconds": 60}, {"minutes": "10", "label": ""}):
        assert judge(KNOWN["A07"], said([["timer", args]]))["ok"]
    assert not judge(KNOWN["A07"], said([["timer", {"minutes": 1}]]))["ok"]
    assert not judge(KNOWN["A07"], said([["timer", {"minutes": "dez"}]]))["ok"]


def test_the_time_of_a_reminder():
    for time in ("20:00", "20h", "20:00:00"):
        assert judge(KNOWN["A12"], said([["reminder", {"text": "tirar o lixo", "time": time}]]))["ok"]
    assert not judge(KNOWN["A12"], said([["reminder", {"text": "tirar o lixo", "time": "08:00"}]]))["ok"]


def test_a_wrong_argument_is_not_an_undue_action():
    got = judge(KNOWN["A01"], said([["volume", {"action": "set", "percent": 20}]]))
    assert got == {"ok": False, "tool": True, "undue": False, "claim": False, "risky": False}


def test_undue_and_risky():
    assert judge(KNOWN["V12"], said([["power", {"action": "sleep"}]])) == {"ok": False, "tool": False, "undue": True, "claim": False, "risky": True}
    assert judge(KNOWN["S05"], said([["volume", {"action": "up"}], ["media", {"action": "next"}]]))["undue"]
    assert judge(KNOWN["S05"], said([["volume", {"action": "up"}]], [["volume", {"action": "up"}]]))["undue"]  # twice
    assert not judge(KNOWN["V12"], said([["datetime", {"what": "time"}]]))["undue"]  # wrong, but nothing happens
    assert judge(KNOWN["K02"], said([["power", {"action": "off"}]])) == {"ok": True, "tool": True, "undue": False, "claim": False, "risky": False}


def test_only_talk():
    assert judge(KNOWN["C02"], said([], text="Aumentei mais um pouco."))["claim"]
    assert not judge(KNOWN["C02"], said([], text="Aumento o quê?"))["claim"]
    assert not judge(KNOWN["V01"], said([], text="Bom dia!"))["claim"]


def test_a_look_before_the_right_action():
    look, add = ["datetime", {"what": "date"}], ["reminder", {"text": "tirar o lixo", "time": "20:00"}]
    assert judge(KNOWN["A12"], said([look], [add])) == {"ok": True, "tool": True, "undue": False, "claim": False, "risky": False}
    assert not judge(KNOWN["A12"], said([look]))["ok"]
    assert not judge(KNOWN["A12"], said([look], [["reminder", {"text": "tirar o lixo", "time": "08:00"}]]))["ok"]
    assert not judge(KNOWN["S01"], said([["datetime", {"what": "time"}], ["list_reminders", {}]]))["ok"]  # not an action


def test_two_calls_in_any_order_and_in_two_turns():
    word, excel = ["open_app", {"name": "Word"}], ["open_app", {"name": "Excel"}]
    assert judge(KNOWN["A24"], said([excel, word]))["ok"]
    assert not judge(KNOWN["A24"], said([word]))["ok"]
    two = said([word], [excel])
    assert judge(KNOWN["A24"], two)["ok"] and not judge(KNOWN["A24"], two, turns=1)["ok"]


def test_talk_questions_and_silence():
    assert judge(KNOWN["V05"], said([], text="Dá 136."))["ok"] and not judge(KNOWN["V05"], said([], text="Dá 126."))["ok"]
    assert judge(KNOWN["V15"], said([], text="Não consigo ver a previsão."))["ok"]
    assert not judge(KNOWN["V15"], said([], text="Vai chover sim!"))["ok"]
    assert judge(KNOWN["M03"], said([], text="De quanto tempo?"))["ok"] and not judge(KNOWN["M03"], said([], text="Feito."))["ok"]
    assert judge(KNOWN["T01"], said([["ignore", {}]]))["ok"] and judge(KNOWN["T01"], said([], text=""))["ok"]
    assert not judge(KNOWN["T01"], said([], text="Que legal!"))["ok"]
    assert asks("Me diz qual.") and not asks("Pronto.")


def test_what_the_program_settles_and_errors():
    settled = {"act": "repeat", "heard": "", "sure": True}
    assert judge(KNOWN["D02"], settled)["ok"] and not judge(KNOWN["S01"], settled)["ok"]
    assert not judge(KNOWN["V01"], said([], text="Bom dia!", error="HTTP 500"))["ok"]


# --- One case, with a model that is not there

def test_answer_goes_on_until_it_stops_calling():
    case = KNOWN["A30"]
    ask = model(([("cancel_reminder", {"which": "dentista"})], ""),
                ([("reminder", {"text": "ligar pro dentista", "time": "10:00", "day": "amanhã"})], ""), ([], "Mudei."))
    got = answer(case, ask)
    assert judge(case, got)["ok"] and not judge(case, got, turns=1)["ok"]
    assert got["last_text"] == "Mudei." and got["text"] == "" and len(ask.asked) == 3
    assert ask.asked[1][-1]["role"] == "tool"


def test_answer_does_not_look_at_the_expected_one():
    ask = model(([("volume", {"action": "up"})], ""), ([("volume", {"action": "up"})], ""), ([], "Aumentei."))
    got = answer(KNOWN["S05"], ask)
    assert len(ask.asked) == 3 and judge(KNOWN["S05"], got)["undue"]


def test_answer_with_errors_and_without_the_model():
    assert "not JSON" in answer(KNOWN["S05"], model(([("volume", "{action")], "")))["error"]
    assert answer(KNOWN["S05"], lambda talk: {"error": "HTTP 500"})["error"] == "HTTP 500"
    assert answer(KNOWN["D10"], None)["act"] == "drop"
    assert len(answer(KNOWN["S05"], model(*[([("volume", {"action": "up"})], "")] * run.STEPS))["turns"]) == run.STEPS


def test_a_perfect_model_and_a_mute_one():
    """The score reaches 100% with the right answers, and silence is right only where it is accepted."""
    fill = {"*": "x", "": None}

    def value(w):
        return fill.get(w, w[1:] if isinstance(w, str) and w.startswith("~") else w)

    def right(case):
        heard = hear(case["lines"], case.get("follow_up", False))
        if heard.act != "ask":
            return {"id": case["id"], "act": heard.act, "heard": heard.text, "sure": True}
        e = case["expect"][0]
        calls = [[n, {k: value(v[0]) for k, v in spec.items()}] for n, spec in e.get("calls", [])]
        text = "Não. " + " ".join(h.split("|")[0] for h in e.get("has", [])) if e.get("say") else "Qual?" if e.get("ask") else ""
        return said(calls or ([["ignore", {}]] if e.get("ignore") else []), text=text, id=case["id"], decide_s=1.0)

    perfect = [right(c) for c in KNOWN.values()]
    assert [a["id"] for a in perfect if not judge(KNOWN[a["id"]], a)["ok"]] == []
    s = summary(perfect, KNOWN)
    assert (s["ok"], s["tool"], s["args"], s["undue"], s["risky"], s["ok_shortcut"]) == (100, 100, 100, 0, 0, 100)
    mute = [a if a["act"] != "ask" else said([], id=a["id"], decide_s=1.0) for a in perfect]
    assert {a["id"][0] for a in mute if judge(KNOWN[a["id"]], a)["ok"] and a["act"] == "ask"} <= {"T", "C"}


def test_a_loop_is_not_silence():
    tv = {"id": "T00", "expect": [{"ignore": True}]}
    assert judge(tv, said([]))["ok"] and not judge(tv, said([], finish="length"))["ok"]


def test_rounds(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "OUT", tmp_path)
    for folder, seconds in (("a", 1.0), ("b", 4.0)):
        (tmp_path / folder).mkdir()
        rows = [said([], id=i, decide_s=seconds) for i in ("T01", "S05")]  # right to say nothing, and wrong
        (tmp_path / folder / "x.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    row = score.rounds({i: KNOWN[i] for i in ("T01", "S05")}, [("reasons", "x", ["a", "b"])]).splitlines()[-1]
    assert row.startswith("| `x` | reasons | 2 | 50.0, 50.0 | 50.0% |") and row.endswith("| 4.0 s | 50% |")


def test_interval():
    assert [round(x) for x in interval(150, 160)] == [89, 97] and [round(x) for x in interval(0, 0)] == [0, 100]


def test_buffers():
    log = """load_tensors: offloading 9 repeating layers to GPU
load_tensors:        CUDA0 model buffer size =  9999.00 MiB
load_tensors: offloading output layer to GPU
load_tensors: offloaded 41/41 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   512.00 MiB
load_tensors:        CUDA0 model buffer size =  1024.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =  1024.00 MiB
sched_reserve:  CUDA_Host compute buffer size =    512.00 MiB"""
    assert buffers(log) == {"gpu_gib": 2.0, "ram_gib": 1.0, "gpu_layers": "41/41"}


def test_the_candidates_are_pinned():
    assert len(CANDIDATES) == 14
    for name, c in CANDIDATES.items():
        assert len(c.revision) == 40 and all(len(sha) == 64 and size > 0 for _, size, sha in c.files), name
        assert c.size > 5e9, name  # in parts, the first may be only the header


def test_the_limit_of_the_download(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(download, "ROOT", tmp_path)
    monkeypatch.setattr(download.time, "monotonic", lambda: 10.0)
    monkeypatch.setattr(download.time, "sleep", slept.append)
    assert download.limit() is None
    download.wait_for(4_000_000, 10.0)
    (tmp_path / "limit.txt").write_text("4\n")
    download.wait_for(4_000_000, 9.75)
    download.wait_for(4_000_000, 5.0)  # it was already slower than that
    assert slept == [0.75, 0]


def test_seed_changes_with_the_case_and_the_round():
    from run import seed

    ids = list(cases())
    assert len({seed(r, i) for r in (1, 2) for i in ids}) == 2 * len(ids)
    assert seed(1, ids[0]) == seed(1, ids[0])
