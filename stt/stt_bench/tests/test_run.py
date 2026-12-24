import json
import sys
import wave

import pytest

import run

RUNNER = """
import json, sys
o = dict(zip(sys.argv[1::2], sys.argv[2::2]))
with open(o["--out"], "w") as out:
    print(json.dumps({"load_ms": 1}), file=out)
    for item in map(json.loads, open(o["--list"])):
        print(json.dumps({"id": item["id"], "text": open(item["wav"]).read()}), file=out)
"""


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DATA", tmp_path / "data")
    clip = tmp_path / "data/commands/clean/r1_01.wav"
    clip.parent.mkdir(parents=True)
    clip.write_text("bom dia")
    return tmp_path / "data"


@pytest.mark.parametrize("wav", [
    "commands/clean/r1_01.wav",
    r"C:\gone\data\stt_bench\data\commands\clean\r1_01.wav",
    "/gone/stt_bench/data/commands/clean/r1_01.wav",
])
def test_wav_path(data, wav):
    assert run.wav_path(wav) == data / "commands/clean/r1_01.wav"


def test_wav_path_elsewhere(data, tmp_path):
    (tmp_path / "other.wav").touch()
    assert run.wav_path(str(tmp_path / "other.wav")) == tmp_path / "other.wav"
    for wav in ("commands/clean/r1_02.wav", r"C:\gone\data\commands\clean\r1_02.wav", r"C:\gone\r1_01.wav"):
        with pytest.raises(SystemExit, match="r1_0"):
            run.wav_path(wav)


def test_run_gives_full_paths_to_the_runner(data, tmp_path, monkeypatch):
    (tmp_path / "runner.py").write_text(RUNNER)
    monkeypatch.setattr(run, "WHISPER", [sys.executable, str(tmp_path / "runner.py")])
    wavs = ["commands/clean/r1_01.wav", r"C:\gone\data\commands\clean\r1_01.wav"]
    (data / "commands.jsonl").write_text("".join(json.dumps({"id": i, "wav": w}) + "\n" for i, w in enumerate(wavs)))
    out = tmp_path / "out/whisper.commands.jsonl"
    assert run.run("whisper-turbo-gpu", data / "commands.jsonl", out)["load_ms"] == 1
    assert run.rows_of(out) == [{"id": 0, "text": "bom dia"}, {"id": 1, "text": "bom dia"}]
    assert list(out.parent.iterdir()) == [out]


LUNA = """
import json, sys
times = iter(range(1000))
for line in sys.stdin:
    event = json.loads(line)
    if "bad" in event["wav"]:
        print(json.dumps({**event, "error": "no such file"}), flush=True)
    else:
        print(json.dumps({**event, "text": "são", "confidence": 0.9, "stt_ms": next(times)}), flush=True)
"""


@pytest.fixture
def luna(data, tmp_path, monkeypatch):
    """A luna_stt that takes 0, 1, 2... ms, and three clips of 2 s."""
    (tmp_path / "luna.py").write_text(LUNA, encoding="utf-8")
    monkeypatch.setattr(run, "LUNA", [sys.executable, str(tmp_path / "luna.py")])
    monkeypatch.setattr(run, "OUT", tmp_path / "out")
    monkeypatch.setattr(run, "PAUSE_S", 0)
    for name in ("a", "b", "bad"):
        with wave.open(str(data / f"{name}.wav"), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", None))
            w.writeframes(bytes(64000))

    def lists(**names):
        for file, clips in names.items():
            (data / f"{file}.jsonl").write_text("".join(json.dumps({"id": c, "wav": f"{c}.wav"}) + "\n" for c in clips))

    return lists


def test_luna_stt_repeats_like_the_runner(luna, data, tmp_path):
    luna(commands=["a", "b"])
    out = tmp_path / "out/luna.jsonl"
    assert run.run("luna-stt", data / "commands.jsonl", out, "--threads", "2", "--repeat", "3")["first_ms"] == 0
    rows = [(r["id"], r["text"], r["ms"], r["ms_new"], r["audio_s"]) for r in run.rows_of(out)]
    assert rows == [("a", "são", 2, 1, 2.0), ("b", "são", 5, 4, 2.0)]


def test_a_clip_luna_stt_cannot_read_is_named(luna, data, tmp_path):
    luna(commands=["a", "bad", "b"])
    with pytest.raises(SystemExit, match="bad of commands.jsonl: no such file"):
        run.run("luna-stt", data / "commands.jsonl", tmp_path / "out/luna.jsonl")
    assert not (tmp_path / "out/luna.jsonl").exists()


def test_latency_with_few_commands_and_no_nvidia_gpu(luna, monkeypatch):
    monkeypatch.setattr(run, "Vram", None)  # not even asked for on the CPU
    luna(commands=["a", "b"], mls=["b"])
    run.latency(["luna-stt"])
    results = json.loads((run.OUT / "latency.json").read_text())
    assert [(r["threads"], r["vram_mb"], "paused_ms" in r) for r in results] == [(2, 0, False), (4, 0, True), (8, 0, False)]
