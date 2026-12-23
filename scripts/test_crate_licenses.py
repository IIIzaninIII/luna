"""python -m unittest discover -s scripts"""

import tempfile
import unittest
from pathlib import Path

from crate_licenses import linked, notices


class CrateLicenses(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def crate(self, name: str, files: dict[str, str]) -> dict:
        for file, text in {"Cargo.toml": "", **files}.items():
            path = self.root / name / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return {"name": name, "version": "1.0.0", "license": "MIT", "manifest_path": str(self.root / name / "Cargo.toml")}

    def test_linked(self):
        tree = "luna_engine v0.1.0 (C:\\a folder\\engine)\nnom v7.1.3\nserde v1.0.0 (*)\nnom v7.1.3 (*)\n\n"
        self.assertEqual(linked(tree), {("luna_engine", "0.1.0"), ("nom", "7.1.3"), ("serde", "1.0.0")})

    def test_every_text_once_with_its_crates(self):
        packages = [
            self.crate("b", {"LICENSE-MIT": "the same text\n"}),
            self.crate("a", {"license.md": "the same text", "src/tables/LICENSE-UNICODE": "of the tables"}),
            self.crate("c", {"COPYING": "of c", "src/license.rs": "code"}),
        ]
        out = notices(packages, {})
        self.assertEqual(out.count("the same text"), 1)
        for expected in ("\na 1.0.0, b 1.0.0\n", "of the tables", "of c", "- c 1.0.0: MIT"):
            self.assertIn(expected, out)
        self.assertNotIn("code", out)

    def test_no_text(self):
        packages = [self.crate("a", {"LICENSE": " \n"}), self.crate("b", {"README.md": "MIT"})]
        with self.assertRaisesRegex(SystemExit, "a 1.0.0, b 1.0.0"):
            notices(packages, {})
        # the table is for one version: another one is to be looked at again
        with self.assertRaisesRegex(SystemExit, "in: b 1.0.0"):
            notices(packages, {"a 1.0.0": "looked at", "b 0.9.0": "looked at"})
        self.assertIn("looked at", notices(packages, {"a 1.0.0": "looked at", "b 1.0.0": "looked at too"}))


if __name__ == "__main__":
    unittest.main()
