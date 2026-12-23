"""Tests of cut.py on noise, without livekit (needs numpy). Run: python -m unittest discover -s wakeword/collect"""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

RATE = 16000


class ShardWriter:
    """The files of livekit's: one for every 10 rows."""

    def __init__(self, root, split, rate):
        self.data, self.split, self.rows, self.shard = root / "data", split, [], 0

    def add(self, audio, meta):
        self.rows.append(meta["id"])
        if len(self.rows) == 10:
            self.flush()

    def flush(self):
        if self.rows:
            self.data.mkdir(parents=True, exist_ok=True)
            (self.data / f"{self.split}-{self.shard:05d}.parquet").write_text(json.dumps(self.rows))
            self.rows, self.shard = [], self.shard + 1


dataset = types.SimpleNamespace(ShardWriter=ShardWriter)
with mock.patch.dict(sys.modules, {"livekit_wakeword_bench": mock.MagicMock(), "livekit_wakeword_bench.dataset": dataset}):
    import cut


def record(folder, session, utterances):
    """A session with a prompt every 4 s and 0.8 s of noise, 1 s after each one, for speech."""
    audio = np.zeros((utterances + 1) * 4 * RATE, np.int16)
    prompts = []
    for i in range(utterances):
        start = int((i * 4 + 1) * RATE)
        audio[start: start + int(0.8 * RATE)] = np.random.default_rng(i).normal(0, 3000, int(0.8 * RATE))
        prompts.append({"prompt_s": i * 4.0, "text": "ei luna", "label": 1, "style": ""})
    with wave.open(str(folder / f"{session}.wav"), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", None))
        w.writeframes(audio.tobytes())
    meta = {"session": session, "period_s": 4.0, "ambient_s": 0, "utterances": prompts}
    (folder / f"{session}.json").write_text(json.dumps(meta))


class Cut(unittest.TestCase):
    def test_a_constant_background_has_no_speech(self):
        audio = np.tile(np.array([500, -500], np.int16), 2 * RATE)
        self.assertIsNone(cut.find_speech(audio, 0, 4, cut.pause_level(audio)))

    def test_nothing_of_the_run_before_stays(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder, "recordings")
            src.mkdir()

            def run():
                with mock.patch.object(sys, "argv", ["cut.py", "--input", str(src), "--out", folder]), \
                        contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO())):
                    cut.main()
                rows = [r for f in Path(folder).glob("parquet_real/data/*") for r in json.loads(f.read_text())]
                test = Path(folder, "clips", "test")
                clips = {f.name for f in test.glob("*.wav")}
                self.assertEqual(clips, {t["file"] for t in json.loads((test / "test.json").read_text())})
                return {r[:-len("_000-r0")] for r in rows}, clips

            record(src, "a", 8)
            record(src, "b", 8)
            self.assertEqual(run()[0], {"real-a", "real-b"})
            (src / "b.json").unlink()
            sessions, clips = run()
            self.assertEqual((sessions, len(clips)), ({"real-a"}, 2))
            # and a wrong folder deletes nothing
            (src / "a.json").unlink()
            with self.assertRaises(SystemExit):
                run()
            # nor does an ambient session shorter than one chunk, or a full disk
            record(src, "c", 0)
            (src / "c.json").write_text((src / "c.json").read_text().replace('"ambient_s": 0', '"ambient_s": 1'))
            with self.assertRaises(SystemExit):
                run()
            record(src, "d", 8)
            with mock.patch.object(cut.json, "dumps", side_effect=OSError("disk full")), self.assertRaises(OSError):
                run()
            self.assertEqual({f.name for f in Path(folder, "clips", "test").glob("*.wav")}, clips)
            self.assertTrue(list(Path(folder).glob("parquet_real/data/*")))
            run()
            self.assertFalse(Path(folder, "clips_new").exists())


if __name__ == "__main__":
    unittest.main()
