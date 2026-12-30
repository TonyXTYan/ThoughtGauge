import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
EX = os.path.join(ROOT, "examples")

from thoughtgauge import ncd, ratios, text, transcripts  # noqa: E402


class TestText(unittest.TestCase):
    def test_cond_bits_short_text_is_small(self):
        self.assertLess(text.cond_bits("hello world"), 400)

    def test_prose_tokens_order_of_magnitude(self):
        prose = open(os.path.join(EX, "sample_paper.md")).read()
        whole, chunked = text.prose_tokens(prose)
        est = text.est_tokens(prose)
        self.assertTrue(0.3 * est < whole < 3 * est, (whole, est))
        self.assertEqual(whole, chunked)


class TestRatios(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(ratios.classify("ok, go ahead", set())[0], "ack")
        self.assertEqual(ratios.classify("/compact", set())[0], "command")
        c, l, s = ratios.classify("Fit amplitude envelopes per cycle and compare models with AIC", set())
        self.assertEqual(c, "strict")
        self.assertGreater(s, 0)
        self.assertEqual(ratios.classify("that is wrong, use the other file", set())[0], "strict")

    def test_strip_pasted(self):
        t = "look at this\n```\nTraceback\n  File x\n```\n> quoted line\nand fix it"
        self.assertEqual(ratios.strip_pasted(t), "look at this\n \nand fix it")


class TestTranscripts(unittest.TestCase):
    def test_extract_sample(self):
        paths = sorted(os.path.join(EX, "logs", f) for f in os.listdir(os.path.join(EX, "logs")))
        rows = transcripts.read_any(paths)
        turns = transcripts.add_controls(transcripts.to_turns(rows, min_reply=100))
        self.assertEqual(len(turns), 5)
        for t in turns:
            self.assertNotEqual(t["id"].split("|")[1], None)
            self.assertIn("shuffled_human", t)
        files = transcripts.replay_writes([os.path.join(EX, "logs", "session_pendulum.jsonl")])
        self.assertIn("def envelope_fit", list(files.values())[0])

    def test_redact(self):
        r = transcripts.redact("key sk-abcdefghijklmnopqrstuv and me@example.org at 192.168.1.20")
        self.assertNotIn("sk-abc", r)
        self.assertNotIn("example.org", r)
        self.assertNotIn("192.168", r)


class TestNCD(unittest.TestCase):
    def test_ncd_self_smaller_than_other(self):
        a = open(os.path.join(EX, "sample_paper.md")).read()[:1500]
        b = "The logger reads the photodiode voltage through the ADC at 1 kHz and writes CSV files."
        self.assertLess(ncd.ncd(a, a[:800]), ncd.ncd(a, b))


class FakeLM:
    """Unigram model over words that has read its own history: enough to exercise share.LMGauge."""
    class hf:
        bos_token_id = 0
        vocab = {}

        def __new__(cls, text, add_special_tokens=False):
            return {"input_ids": [cls.vocab.setdefault(w, len(cls.vocab) + 1) for w in text.split()]}

    def new(self):
        return []

    def step(self, state, ids):
        rows = []
        for i in ids:
            state.append(i)
            rows.append({j: (state.count(j) + 0.01) / (len(state) + 10) for j in set(state)} | {None: 0.01 / (len(state) + 10)})
        return rows

    def pick(self, lp, nxt):
        return [-math.log2(r.get(j, r[None])) for r, j in zip(lp, nxt)]

    def last(self, lp):
        return lp[-1:]

    def cat(self, a, b):
        return a + b


class TestShare(unittest.TestCase):
    ASK = "Fit the ringdown with two exponentials and report the slower lifetime with its bootstrap interval."
    REPLY = ("Two exponentials fit the ringdown well. The slower lifetime is 41 ms, with a bootstrap interval of 39 to 43 ms, "
             "and the faster one is 6 ms. I kept the first millisecond out because the detector was still saturated there.")

    def rows(self, *user, reply=REPLY):
        return [dict(tool="T", session_id="s", ts="0", role="user", kind=k, text=t) for k, t in user] + [
            dict(tool="T", session_id="s", ts="1", role="assistant", kind="other", text=reply)]

    def score(self, rows, gauge=None):
        from thoughtgauge import share
        gauge = gauge or share.NgramGauge()
        turns, n = share.session_turns(rows)["s"]
        return share.share(share.combine(turns, [gauge(t) for t in turns], n), gauge.stretch)

    def test_own_prompt_scores_and_unrelated_does_not(self):
        r = self.score(self.rows(("typed", self.ASK)))
        self.assertTrue(0.03 < r["low"] <= r["reading"] <= r["high"], r)
        self.assertTrue(r["valid"])
        r = self.score(self.rows(("typed", "Please order the blue curtains for the upstairs hallway before noon on Friday, thanks.")))
        self.assertLess(r["low"], 0.01)

    def test_pasted_text_earns_nothing(self):
        r = self.score(self.rows(("pasted", self.ASK), ("typed", "have a look")))
        self.assertLess(r["low"], 0.01)
        r = self.score(self.rows(("typed", "have a look\n```\n" + self.ASK + "\n```")))
        self.assertLess(r["low"], 0.01)

    def test_unread_output_counts_as_the_models(self):
        rows = self.rows(("typed", self.ASK))
        a = self.score(rows)
        extra = [dict(_mark="hook", session_id="s", ts="2"),
                 dict(tool="T", session_id="s", ts="3", role="assistant", kind="other", text=self.REPLY)]
        b = self.score(rows + extra)
        self.assertAlmostEqual(a["reading"] / b["reading"], 2, places=6)

    def test_a_run_of_messages_stays_one_turn(self):
        from thoughtgauge import share
        rows = self.rows(("typed", self.ASK), ("typed", "Keep it short.\n```\nreference code\n```"))
        turns, _ = share.session_turns(rows)["s"]
        self.assertEqual([t["human"] for t in turns], [self.ASK + "\n\nKeep it short."])
        self.assertIn("reference code", turns[0]["context"])

    def test_comments_on_a_page_are_the_persons_words(self):
        rows = self.rows(("other", self.ASK))
        self.assertLess(self.score_or_zero(rows), 0.01)
        rows[0]["sub"] = "artifact_comment"
        self.assertGreater(self.score_or_zero(rows), 0.03)

    def score_or_zero(self, rows):
        from thoughtgauge import share
        g = share.NgramGauge()
        ts, n = share.session_turns(rows)["s"]
        return share.share(share.combine(ts, [g(t) for t in ts], n))["low"]

    def test_session_without_typed_words_is_the_models(self):
        from thoughtgauge import share
        rows = self.rows(("typed", self.ASK))
        rows += [dict(r, session_id="p", kind="pasted" if r["role"] == "user" else r["kind"]) for r in rows]
        g = share.NgramGauge()
        parts = [share.combine(ts, [g(t) for t in ts], n) for ts, n in share.session_turns(rows).values()]
        one, both = share.share(parts[0]), share.share(share.pool(parts))
        self.assertEqual(share.share(parts[1])["high"], 0)
        self.assertAlmostEqual(one["reading"] / both["reading"], 2, places=6)

    def test_a_miscalibrated_scorer_credits_words_that_changed_nothing(self):
        """Why the range is an estimate. Four equally likely prompts; the model writes A whatever it is told,
        so the prompt's true influence is zero. A coherent scorer that expects A only after prompt A disagrees."""
        from thoughtgauge import share
        given_a, given_other = 0.99, 0.01
        score = dict(own=-math.log2(given_a), none=-math.log2((given_a + 3 * given_other) / 4),
                     ctrl=[-math.log2(given_other)] * 3, typed=2.0, seen=1.0)
        r = share.share(share.combine([dict(human="A", reply="A", reply_chars=1)], [score], 1))
        self.assertAlmostEqual(r["low"], 0.2945, places=4)
        self.assertTrue(r["valid"])   # nothing in the log gives it away

    def test_report_calls_itself_an_estimate(self):
        import contextlib
        import io
        from thoughtgauge import share
        with contextlib.redirect_stdout(io.StringIO()) as o:
            share.main([os.path.join(EX, "logs")])
        self.assertIn("not a guarantee", o.getvalue())
        self.assertIn("does not measure ideas", o.getvalue())
        self.assertNotIn("came from you", o.getvalue())   # the log can't show that, see the test above

    def test_readme_shows_the_output_and_never_the_75_percent_alone(self):
        import contextlib
        import io
        from thoughtgauge import share
        with contextlib.redirect_stdout(io.StringIO()) as o:
            share.main([os.path.join(EX, "logs")])
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        self.assertIn([ln for ln in o.getvalue().splitlines() if ln.startswith("Estimated share")][0], readme)
        for part in readme.split("\n\n"):
            if "75%" in part:
                self.assertIn("31%", part)

    def test_rollback_leaves_no_trace(self):
        from thoughtgauge import share
        g = share.NgramGauge()
        t = share.session_turns(self.rows(("typed", self.ASK)))["s"][0][0]
        a = g(t)
        t["controls"] = t["controls"][::-1]
        self.assertEqual(a["ctrl"], g(t)["ctrl"][::-1])

    def test_language_model_gauge(self):
        from thoughtgauge import share
        r = self.score(self.rows(("typed", self.ASK)), share.LMGauge(FakeLM(), "fake"))
        self.assertTrue(0 < r["reading"] <= r["high"] and r["valid"], r)

    def test_cli(self):
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
        p = subprocess.run([sys.executable, "-m", "thoughtgauge", "share", os.path.join(EX, "logs"), "--json", "--files"],
                           capture_output=True, text=True, env=env)
        got = [json.loads(ln) for ln in p.stdout.splitlines()]
        self.assertEqual(len(got), 2, p.stderr)
        for g in got:
            self.assertTrue(0 < g["low"] <= g["reading"] <= g["high"] <= 1)
            self.assertNotIn("text", g)

    def test_edit_counts_added_lines_only(self):
        self.assertEqual(transcripts.written_text("Edit", {"old_string": "a\nb", "new_string": "a\nb\nb\nc"}), "b\nc")


class TestRmdLabel(unittest.TestCase):
    def test_report_says_experimental_and_warns_about_the_default_judge(self):
        import contextlib
        import io
        from thoughtgauge import rmd
        self.assertIn("EXPERIMENTAL", rmd.__doc__)
        for judge, warned in ((rmd.DEFAULT_JUDGE, True), ("lmstudio:qwen/qwen3.8-27b", False)):
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(os.path.join(d, "papers"))
                with open(os.path.join(d, "run_config.json"), "w") as f:
                    json.dump({"judge": judge}, f)
                with contextlib.redirect_stdout(io.StringIO()) as o:
                    rmd.main(["report", "--out", d])
                with open(os.path.join(d, "results.md")) as f:
                    md = f.read()
                for t in (o.getvalue(), md):
                    self.assertIn("not the author's contribution", t)
                    self.assertEqual("Do not rely on these numbers" in t, warned)


class TestNgram(unittest.TestCase):
    def test_prompt_lowers_surprisal(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        from thoughtgauge import ngram
        rows = [json.loads(l) for l in open(os.path.join(EX, "sample_scoring_set.jsonl"))]
        G, per = ngram.load_bg(rows)
        G = {h: dict(c) for h, c in G.items()}
        per = {k: {h: dict(c) for h, c in v.items()} for k, v in per.items()}
        ngram.init((G, per, False, 300))
        key = ngram.session_key(rows[0])
        out = ngram.score_session((key, [r for r in rows if ngram.session_key(r) == key][:1]))
        self.assertGreater(out[0]["pmi"], 0)


class FakeTok:
    bos_token_id = 0
    eos_token_id = 0
    unk_token_id = None

    def __call__(self, t, add_special_tokens=False):
        return {"input_ids": [1 + (ord(c) % 60) for c in t]}


class FakeLM:
    """Unigram-with-cache model: tokens seen before become likelier. Enough to test the plumbing."""
    hf = FakeTok()

    def new(self):
        return {"seen": [1.0] * 64}

    def step(self, st, ids):
        rows = []
        for i in ids:
            st["seen"][i] += 5
            z = sum(st["seen"])
            rows.append([math.log(v / z) for v in st["seen"]])
        return rows

    def pick(self, lp, nxt):
        return [-lp[j][x] / math.log(2) for j, x in enumerate(nxt)]

    def kl(self, a, b):
        return sum(sum(math.exp(p) * (p - q) for p, q in zip(ra, rb)) for ra, rb in zip(a, b)) / math.log(2)

    def last(self, lp):
        return lp[-1:]

    def cat(self, a, b):
        return list(a) + list(b)


class TestPMI(unittest.TestCase):
    def test_run_turn_with_fake_model(self):
        from thoughtgauge import pmi
        S, KL, n = pmi.run_turn(FakeLM(), [text.fmt("", "damped pendulum fit"), text.fmt("", "")],
                                " the damped pendulum fit gives gamma", 512)
        self.assertEqual(n, len(" the damped pendulum fit gives gamma"))
        self.assertLess(S[0], S[1])          # the prompt makes the reply less surprising
        self.assertGreater(KL[1], 0)


class TestRMD(unittest.TestCase):
    def test_mock_run(self):
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
            p = subprocess.run([sys.executable, "-m", "thoughtgauge", "rmd", "run", os.path.join(EX, "sample_paper.md"),
                                "--out", d, "--decoder", "mock", "--judge", "mock"], env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
            res = json.load(open(os.path.join(d, "papers", "sample_paper", "result.json")))
            self.assertEqual(sorted(res["curve"], key=int), ["0", "10", "20", "50", "100", "200", "500", "1000"])


if __name__ == "__main__":
    unittest.main()
