"""Resume only a compatible PMI run, without loading any real model."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from thoughtgauge import pmi  # noqa: E402


def fake_run(_lm, prefixes, _reply, _max_ctx):
    return [float(i + 1) for i in range(len(prefixes))], [0.0] * len(prefixes), 1


class TestPMIResume(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.data, self.out = Path(d.name) / "input.jsonl", Path(d.name) / "out.jsonl"
        self.rows = [dict(id=i, surface="synthetic", context="", human="hello",
                          shuffled_human="other", reply="a reply") for i in (1, 2)]
        self.write_input()

    def write_input(self):
        self.data.write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def run_cli(self, *extra):
        with patch.object(pmi, "TorchLM") as torch, patch.object(pmi, "MlxLM") as mlx, \
                patch.object(pmi, "run_turn", side_effect=fake_run), contextlib.redirect_stderr(io.StringIO()):
            pmi.main(["--model", "model-A", "--data", str(self.data), "--out", str(self.out), *extra])
        return torch, mlx

    def contents(self):
        return [json.loads(line) for line in self.out.read_text().splitlines()]

    def test_compatible_resume_uses_one_meta_line(self):
        self.run_cli("--limit", "1")
        self.run_cli()
        rows = self.contents()
        self.assertEqual([r["id"] for r in rows[1:]], [1, 2])
        self.assertIn("input_sha256", rows[0]["meta"])

    def test_metadata_only_run_resumes_without_duplicate_header(self):
        self.run_cli("--limit", "1")
        self.out.write_text(json.dumps(self.contents()[0]) + "\n")
        self.run_cli()
        self.assertEqual([r["id"] for r in self.contents()[1:]], [1, 2])

    def test_mismatches_are_rejected_without_append(self):
        self.run_cli("--limit", "1")
        initial = self.out.read_bytes()
        for extra in (("--model", "model-B"), ("--dtype", "float16"), ("--max-ctx", "512"),
                      ("--backend", "mlx")):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.run_cli(*extra)
            self.assertEqual(self.out.read_bytes(), initial)
        self.rows[1]["reply"] = "changed input"
        self.write_input()
        with self.assertRaises(SystemExit):
            self.run_cli()
        self.assertEqual(self.out.read_bytes(), initial)

    def test_mismatch_rejected_before_model_load(self):
        self.run_cli("--limit", "1")
        initial = self.out.read_bytes()
        with patch.object(pmi, "TorchLM") as torch, patch.object(pmi, "MlxLM") as mlx, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pmi.main(["--model", "model-B", "--data", str(self.data), "--out", str(self.out)])
        torch.assert_not_called()
        mlx.assert_not_called()
        self.assertEqual(self.out.read_bytes(), initial)

    def test_complete_last_row_without_newline_can_resume(self):
        self.run_cli("--limit", "1")
        self.out.write_bytes(self.out.read_bytes().rstrip(b"\n"))
        self.run_cli()
        self.assertEqual([r["id"] for r in self.contents()[1:]], [1, 2])

    def test_mlx_store_change_is_rejected(self):
        self.run_cli("--backend", "mlx", "--store", "/synthetic/store-a", "--limit", "1")
        initial = self.out.read_bytes()
        with self.assertRaises(SystemExit):
            self.run_cli("--backend", "mlx", "--store", "/synthetic/store-b")
        self.assertEqual(self.out.read_bytes(), initial)

    def test_legacy_or_modified_meta_is_rejected(self):
        self.run_cli("--limit", "1")
        rows = self.contents()
        for field in ("script_sha256", "input_sha256"):
            with self.subTest(field=field):
                changed = json.loads(json.dumps(rows))
                changed[0]["meta"].pop(field, None)
                self.out.write_text("".join(json.dumps(row) + "\n" for row in changed))
                initial = self.out.read_bytes()
                with self.assertRaises(SystemExit):
                    self.run_cli()
                self.assertEqual(self.out.read_bytes(), initial)


if __name__ == "__main__":
    unittest.main()
