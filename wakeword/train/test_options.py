"""Tests of the options of the training scripts, without torch or livekit.
Run: python -m unittest discover -s wakeword/train -p test_options.py"""
import sys
import unittest
from unittest import mock

HEAVY = ("torch", "livekit", "livekit.wakeword_train", *(f"livekit.wakeword_train.{m}" for m in (
    "config", "encoders", "export", "loop", "micro", "pipeline")))
with mock.patch.dict(sys.modules, {name: mock.MagicMock() for name in HEAVY}):
    import train_micro
    import train_standard


class Options(unittest.TestCase):
    def test_the_name_may_come_after_the_options(self):
        for argv in (["r3", "--export-only", "--steps", "10"], ["--export-only", "r3", "--steps", "10"],
                     ["--steps", "10", "--export-only", "r3"]):
            args = train_standard.read_args(argv)
            self.assertEqual((args.name, args.steps, args.export_only, args.tv_noise), ("r3", 10, True, None))
            args = train_micro.read_args(argv)
            self.assertEqual((args.teacher, args.steps, args.export_only), ("r3", 10, True))

    def test_defaults(self):
        self.assertEqual(train_standard.read_args(["--tv-noise", "0.15"]).name, "ei_luna_r1")
        self.assertEqual(train_micro.read_args(["--steps", "10"]).teacher, "ei_luna_r2")

    def test_a_mistyped_option_does_not_start_a_training(self):
        for read_args in (train_standard.read_args, train_micro.read_args):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                read_args(["r3", "--export"])


if __name__ == "__main__":
    unittest.main()
