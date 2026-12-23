import json
import sys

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
