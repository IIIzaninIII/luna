"""Tests of the summary in label.py. Run: python -m unittest discover -s wakeword/mining"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from label import summary


def at_threshold(clips, collect=0.3):
    """The "At threshold" line, as {threshold: text}, after 2 h of mining at 0.45; clips are (score, label or None)."""
    events = [{"start": True, "threshold": 0.45, "collect": collect}, {"status": True, "session": "a", "audio_s": 7200}]
    events += [{"file": f"{i}.wav", "session": "a", "audio_s": 60 * i, "max_score": score, "fired": score >= 0.45}
               for i, (score, _) in enumerate(clips)]
    labels = [{"file": f"{i}.wav", "label": label} for i, (_, label) in enumerate(clips) if label]
    with tempfile.TemporaryDirectory() as folder:
        for name, rows in (("events", events), ("labels", labels)):
            Path(folder, f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            summary(Path(folder))
    line = next(l for l in out.getvalue().splitlines() if l.startswith("At threshold: "))
    return dict(part.split(": ") for part in line.removeprefix("At threshold: ").split("  "))


class Summary(unittest.TestCase):
    def test_a_clip_without_a_label_is_not_zero_false_alarms(self):
        clips = [(s, "false") for s in (0.46, 0.52, 0.58, 0.7, 0.9)] + [(s, None) for s in (0.42, 0.38, 0.36, 0.31)]
        self.assertEqual(at_threshold(clips), {"0.35": "3 unlabeled", "0.4": "1 unlabeled", "0.45": "2.50/h",
                                               "0.5": "2.00/h", "0.55": "1.50/h", "0.6": "1.00/h"})

    def test_a_skipped_clip_has_no_label(self):
        table = at_threshold([(0.52, "skip"), (0.7, "false")])
        self.assertEqual((table["0.5"], table["0.55"]), ("1 unlabeled", "0.50/h"))

    def test_with_every_clip_labeled_there_is_a_count_below_the_threshold_too(self):
        table = at_threshold([(0.52, "false"), (0.42, "correct"), (0.36, "false")])
        self.assertEqual((table["0.35"], table["0.4"], table["0.45"]), ("1.00/h", "0.50/h", "0.50/h"))

    def test_nothing_was_saved_below_collect(self):
        table = at_threshold([(0.52, "false"), (0.42, "false")], collect=0.4)
        self.assertEqual((table["0.35"], table["0.4"]), ("below --collect", "1.00/h"))


if __name__ == "__main__":
    unittest.main()
