"""Every command, run the way a person runs it, on made-up sessions. No model, no network."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"
sys.path.insert(0, str(ROOT / "src"))
from thoughtgauge import __version__, cli  # noqa: E402

ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
NO_NUMPY = "import sys; sys.modules['numpy'] = None; from thoughtgauge.cli import main; sys.exit(main(sys.argv[1:]))"


def run(*args, bare=False, env=None):
    """bare=True hides numpy, as in an install with no extras."""
    head = [sys.executable, "-c", NO_NUMPY] if bare else [sys.executable, "-m", "thoughtgauge"]
    return subprocess.run(head + [str(a) for a in args], capture_output=True, text=True, env=env or ENV)


def lines(path):
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines()]


class TestTopLevel(unittest.TestCase):
    def test_help_lists_every_command_and_says_what_it_measures(self):
        for args in ([], ["--help"]):
            p = run(*args)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("does not measure ideas", p.stdout)
            for name in cli.COMMANDS:
                self.assertIn(f"  {name}", p.stdout)

    def test_version(self):
        p = run("--version")
        self.assertEqual(p.returncode, 0)
        self.assertIn(__version__, p.stdout)

    def test_unknown_command_fails(self):
        self.assertEqual(run("shrae").returncode, 2)

    def test_every_command_has_help_without_extras(self):
        for name in cli.COMMANDS:
            with self.subTest(command=name):
                p = run(name, "-h", bare=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn(f"thoughtgauge {name}", p.stdout)


class TestQuickStart(unittest.TestCase):
    """The README's steps, in order."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = Path(d.name)
        self.turns = self.d / "turns.jsonl"
        p = run("extract", EX / "logs", "--out", self.turns, "--min-reply", 100, "--rows", self.d / "rows.jsonl")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_extract_matches_the_example_file(self):
        got, want = lines(self.turns), lines(EX / "sample_scoring_set.jsonl")
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertEqual({k: g[k] for k in w}, w)
        self.assertTrue(all(r["kind"] for r in lines(self.d / "rows.jsonl")))

    def test_ratio_reports_both_sessions(self):
        want = json.loads((EX / "sample_ratios.json").read_text())
        p = run("ratio", EX / "logs", "--out", self.d / "r.json", bare=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        got = json.loads((self.d / "r.json").read_text())
        self.assertEqual(set(got), set(want))
        for s in want:   # the *_prose_tok fields come from lzma, whose output may change between versions
            self.assertEqual(got[s]["turns"], want[s]["turns"])
            for side in ("input", "output"):
                plain = {k: v for k, v in want[s][side].items() if "prose" not in k}
                self.assertEqual({k: got[s][side][k] for k in plain}, plain)
        self.assertEqual(json.loads(run("ratio", EX / "logs").stdout), got)   # no --out prints the same

    def test_ncd_scores_every_turn_without_extras(self):
        p = run("ncd", "--data", self.turns, "--out", self.d / "ncd.jsonl", bare=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        got = lines(self.d / "ncd.jsonl")
        self.assertEqual([r["id"] for r in got], [t["id"] for t in lines(self.turns)])
        self.assertTrue(all(r["ncd_p"] is not None for r in got))

    def test_ngram_scores_every_turn(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        ids = sorted(t["id"] for t in lines(self.turns))
        for extra in ([], ["--no-background", "--workers", 1, "--kl-chars", 50]):
            with self.subTest(extra=extra):
                p = run("ngram", "--data", self.turns, "--out", self.d / "ng.jsonl", *extra)
                self.assertEqual(p.returncode, 0, p.stderr)
                got = lines(self.d / "ng.jsonl")
                self.assertEqual(sorted(r["id"] for r in got), ids)
                for r in got:
                    self.assertAlmostEqual(r["pmi"], r["S_c"] - r["S_cp"], places=9)
                    self.assertGreaterEqual(r["KL_c"], 0)
        self.assertEqual(run("ngram", "--data", self.turns, "--out", self.d / "one.jsonl", "--limit", 1).returncode, 0)
        self.assertEqual(len(lines(self.d / "one.jsonl")), 1)

    def test_ngram_says_what_to_install_when_numpy_is_missing(self):
        p = run("ngram", "--data", self.turns, "--out", self.d / "ng.jsonl", bare=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("thoughtgauge[ngram]", p.stderr)


class TestShareCommand(unittest.TestCase):
    def test_runs_without_extras(self):
        p = run("share", EX / "logs", bare=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("that your words predict", p.stdout)

    def test_worker_count_does_not_change_the_numbers(self):
        a, b = (run("share", EX / "logs", "--json", "--workers", n).stdout for n in (1, 4))
        self.assertEqual(len(a.splitlines()), 2)
        self.assertEqual(a, b)

    def test_no_argument_takes_the_newest_session(self):
        with tempfile.TemporaryDirectory() as home:
            env = dict(ENV, HOME=home, USERPROFILE=home)
            p = run("share", env=env)
            self.assertEqual(p.returncode, 2)
            self.assertIn("no session log found", p.stderr)
            d = Path(home) / ".claude" / "projects" / "demo"
            d.mkdir(parents=True)
            for i, name in enumerate(("session_logger", "session_pendulum")):
                f = d / f"{name}.jsonl"
                f.write_text((EX / "logs" / f.name).read_text(encoding="utf-8"), encoding="utf-8")
                os.utime(f, (1000 + i, 1000 + i))
            p = run("share", "--json", env=env)
            self.assertEqual(p.returncode, 0, p.stderr)
            (row,) = (json.loads(ln) for ln in p.stdout.splitlines())
            self.assertTrue(row["session"].startswith("a0000000"))   # the pendulum session, touched last

    def test_bad_arguments_are_explained(self):
        for args, said in ((["nowhere.jsonl"], "no such file"), ([EX / "logs", "--controls", 1], "at least 2")):
            p = run("share", *args)
            self.assertEqual(p.returncode, 2)
            self.assertIn(said, p.stderr)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "empty.jsonl").write_text("")
            p = run("share", d)
            self.assertEqual(p.returncode, 2)
            self.assertIn("no replies found", p.stderr)


if __name__ == "__main__":
    unittest.main()
