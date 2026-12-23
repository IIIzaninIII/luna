"""prepare.py on a small bench of its own, with noise for speech and a fixed cut in place of luna_vad."""
import io
import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

import prepare

CONFIG = """
recordings = ["{0}/round"]
[noise]
home = ["{0}/kitchen", "{0}/living"]
music = ["{0}/music"]
[tools]
luna_vad = "luna_vad.exe"
[public]
common_voice = "{0}/common_voice.parquet"
mls = "{0}/mls.parquet"
[spoken]
r1_02 = ["acende a luz"]
"""


@pytest.fixture
def bench(tmp_path, monkeypatch):
    def noise(file, seconds):
        audio = np.random.default_rng(0).normal(0, 0.1, seconds * 16_000)
        sf.write(file, audio, 16_000, format="WAV", subtype="PCM_16")

    for folder in ("round", "kitchen", "living", "music", "data"):
        (tmp_path / folder).mkdir()
    for name, seconds in {"round/01": 2, "round/02": 2, "kitchen/a": 5, "living/b": 5, "music/c": 5}.items():
        noise(tmp_path / f"{name}.wav", seconds)
    manifest = {key: {"texto": "liga a luz", "tipo": "direto"} for key in ("01", "02")}
    (tmp_path / "round/manifesto.json").write_text(json.dumps(manifest))
    noise(clip := io.BytesIO(), 1)
    for set_, text in (("common_voice", "sentence"), ("mls", "transcript")):
        table = pa.table({"audio": [{"bytes": clip.getvalue()}] * 3, text: ["bom dia"] * 3})
        pq.write_table(table, tmp_path / f"{set_}.parquet")
    for name in ("luna_vad.exe", "ort.dll", "data/old.wav"):
        (tmp_path / name).touch()
    (tmp_path / "paths.toml").write_text(CONFIG.format(tmp_path.as_posix()), encoding="utf-8")
    places = {"ROOT": "", "DATA": "data", "NEW": "data.new", "OLD": "data.old", "LOCK": "data.lock", "ORT": "ort.dll"}
    for name, place in places.items():
        monkeypatch.setattr(prepare, name, tmp_path / place)
    monkeypatch.setattr(prepare, "vad_cut", lambda tool, wav: (0.5, 1.5, {"decisao_s": 2.0, "motivo": "turno"}))
    monkeypatch.setattr(prepare, "N_SILENCE", 4)
    return tmp_path


def assert_untouched(bench):
    assert [p.name for p in (bench / "data").iterdir()] == ["old.wav"]
    assert not list(bench.glob("data.*"))


@pytest.mark.parametrize("first", [False, True])
def test_the_new_data_has_relative_names_and_nothing_old(bench, first):
    if first:
        shutil.rmtree(bench / "data")
    for left in ("data.new", "data.old"):  # by a run that was killed
        (bench / left).mkdir()
        (bench / left / "left.jsonl").touch()
    prepare.main()
    lists = {p.stem: list(map(json.loads, open(p, encoding="utf-8"))) for p in (bench / "data").glob("*.jsonl")}
    sizes = {name: len(rows) for name, rows in lists.items()}
    assert sizes == {"commands": 10, "silence": 4, "common_voice": 3, "mls": 3}
    assert lists["commands"][5] == {
        "id": "clean/r1_02", "wav": "commands/clean/r1_02.wav", "condition": "clean", "sentence": "02",
        "kind": "direto", "ref": "liga a luz|acende a luz", "decided_s": 2.0, "speech_end_s": 1.5, "reason": "turno",
    }
    names = {row["wav"] for rows in lists.values() for row in rows}
    assert names == {p.relative_to(bench / "data").as_posix() for p in (bench / "data").rglob("*.wav")}
    assert not list(bench.glob("data.*"))


@pytest.mark.parametrize("gone", ["round/02.wav", "living/b.wav", "luna_vad.exe", "ort.dll", "mls.parquet"])
def test_a_missing_file_stops_it_before_it_starts(bench, monkeypatch, gone):
    (bench / gone).unlink()
    monkeypatch.setattr(prepare, "build", lambda *_: pytest.fail("it started"))
    with pytest.raises(SystemExit, match=gone.split("/")[0]):
        prepare.main()
    assert_untouched(bench)


def test_a_wrong_configuration_stops_it_before_it_starts(bench, monkeypatch):
    monkeypatch.setattr(prepare, "build", lambda *_: pytest.fail("it started"))
    config = bench / "paths.toml"
    good = config.read_text(encoding="utf-8")
    config.write_text(good.replace("r1_02", "r1_03"), encoding="utf-8")
    with pytest.raises(SystemExit, match="r1_03"):
        prepare.main()
    config.write_text(good.replace("mls.parquet", "common_voice.parquet"), encoding="utf-8")
    with pytest.raises(SystemExit, match="transcript"):
        prepare.main()
    assert_untouched(bench)


def test_stopping_halfway_keeps_the_old_data(bench, monkeypatch):
    monkeypatch.setattr(prepare, "silence", lambda noises: 1 / 0)  # the commands are ready by then
    with pytest.raises(ZeroDivisionError):
        prepare.main()
    assert_untouched(bench)


def test_a_second_run_at_the_same_time_stops(bench):
    with prepare.alone(), pytest.raises(SystemExit, match="another"):
        prepare.main()
    assert_untouched(bench)
    prepare.main()


def test_an_open_file_keeps_the_old_data(bench):
    with open(bench / "data/old.wav"), pytest.raises(SystemExit, match="stays as it was"):
        prepare.main()
    assert_untouched(bench)
