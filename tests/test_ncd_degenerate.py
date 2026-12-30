"""NCD has no value when the incremental compression denominator is nonpositive."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from thoughtgauge import ncd  # noqa: E402


class TestNCDDegenerate(unittest.TestCase):
    def test_nonpositive_denominator(self):
        # Compressor size quantisation means nonempty texts can add no bits.
        for costs in ((0, 0), (-32, 0), (-32, -64)):
            with self.subTest(costs=costs), patch.object(ncd, "cond_bits", side_effect=(*costs, 32, 32)):
                self.assertIsNone(ncd.ncd("yes", "no"))

    def test_valid_formula_unchanged(self):
        # Even a zero individual cost is allowed when the denominator is positive.
        with patch.object(ncd, "cond_bits", side_effect=(0, 32, 64, 48)):
            self.assertEqual(ncd.ncd("yes", "longer"), 1.5)

    def test_batch_continues_and_writes_null(self):
        def bits(s, _background=None):
            return 0 if s in ("yes", "no") else 32

        rows = [
            dict(id="short", human="no", reply="yes", shuffled_human="longer"),
            dict(id="valid", human="longer", reply="reply", shuffled_human="other"),
        ]
        with tempfile.TemporaryDirectory() as d:
            data, out = Path(d) / "input.jsonl", Path(d) / "output.jsonl"
            data.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with patch.object(ncd, "cond_bits", side_effect=bits), contextlib.redirect_stderr(io.StringIO()):
                ncd.main(["--data", str(data), "--out", str(out)])
            got = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([r["id"] for r in got], ["short", "valid"])
        self.assertIsNone(got[0]["ncd_p"])
        self.assertIsNone(got[0]["ncd_gain"])
        self.assertEqual(got[0]["ncd_q"], 1.0)
        self.assertEqual(got[1]["ncd_p"], 0.0)
        self.assertEqual(got[1]["ncd_gain"], 0.0)

    def test_empty_text_remains_missing(self):
        with patch.object(ncd, "cond_bits") as bits:
            self.assertIsNone(ncd.ncd("   ", "yes"))
            bits.assert_not_called()


if __name__ == "__main__":
    unittest.main()
