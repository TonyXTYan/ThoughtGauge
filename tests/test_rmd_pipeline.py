"""rmd end to end with stand-in models: a queue answered by hand, and a tiny HTTP server on this machine."""
import contextlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from thoughtgauge import rmd  # noqa: E402

PAPER = ROOT / "examples" / "sample_paper.md"
REFERENCE = ROOT / "examples" / "rmd_arxiv_reference"


def quiet(fn, *a, **k):
    """Call fn and return what it printed. A run that failed must not leak into the next test."""
    with contextlib.redirect_stdout(io.StringIO()) as o:
        try:
            fn(*a, **k)
        finally:
            del rmd.FAILED[:]
    return o.getvalue()


class Dir(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = Path(d.name)

    def mock_run(self):
        quiet(rmd.main, ["run", str(PAPER), "--out", str(self.d), "--decoder", "mock", "--judge", "mock"])
        return self.d / "papers" / "sample_paper"


class TestReadingPapers(Dir):
    TEX = r"""\documentclass{article}
\title{Drag on a \emph{small} pendulum}
\begin{document}
\maketitle
\begin{abstract}We measure drag.\end{abstract}
\input{body}
\begin{thebibliography}{9}\bibitem{a} A paper.\end{thebibliography}
\end{document}
"""
    BODY = r"""\section{Method}\label{sec:m}
The period is $T$~\cite{a}. % a private note
\begin{equation}T = 2\pi\sqrt{L/g}\end{equation}
\begin{figure}\includegraphics{x.png}\caption{Decay of the {\bf swing}.}\end{figure}
"""

    def test_tex_keeps_the_text_and_drops_the_rest(self):
        (self.d / "main.tex").write_text(self.TEX)
        (self.d / "body.tex").write_text(self.BODY)
        title, text = rmd.get_target(str(self.d / "main.tex"))
        self.assertIn("pendulum", title)
        for kept in ("## Abstract", "We measure drag.", "## Method", r"$$T = 2\pi\sqrt{L/g}$$", "Figure: Decay of the"):
            self.assertIn(kept, text)
        for dropped in ("private note", "A paper.", "sec:m", "includegraphics", r"\cite"):
            self.assertNotIn(dropped, text)

    def test_arxiv_html(self):
        title, text = rmd.from_arxiv_html(
            "<nav>menu</nav><h1>Cold &amp; slow</h1><p>Atoms at <math alttext=\"T=1\\,\\mu K\"><mi>T</mi></math>"
            "<cite>[3]</cite> fall.</p><section class=\"ltx_bibliography\"><p>Refs</p></section>")
        self.assertEqual(title, "Cold & slow")
        self.assertIn("Atoms at $T=1\\,\\mu K$ fall.", text)
        self.assertNotIn("Refs", text)
        self.assertNotIn("menu", text)

    def test_folder_of_inputs(self):
        for name, body in (("a.md", "x"), ("b.pdf", "x"), ("skip.docx", "x"), (".hidden.md", "x"), ("ids.txt", "# note\n2612.03009\n")):
            (self.d / name).write_text(body)
        got = rmd.expand_inputs([str(self.d), "2411.08356v4"])
        self.assertEqual([os.path.basename(g) for g in got], ["a.md", "b.pdf", "2612.03009", "2411.08356v4"])
        self.assertEqual(rmd.slug_for("arXiv:2411.08356v4"), "arxiv_2411.08356v4")


class TestNumbers(unittest.TestCase):
    CURVE = {str(k): dict(mean=m, words=k, bits=10 * k) for k, m in ((0, 1.0), (10, 0.8), (100, 0.4), (1000, 0.0))}

    def test_interpolation_is_in_log_words(self):
        self.assertEqual(rmd.interp_words(self.CURVE, 0.4), 100)
        self.assertEqual(rmd.interp_words(self.CURVE, 0.6), 32)      # halfway from 10 to 100 in log words
        self.assertEqual(rmd.interp_words(self.CURVE, 0.2, "bits"), 3162)

    def test_a_curve_that_never_gets_there_has_no_value(self):
        flat = {k: dict(v, mean=0.9) for k, v in self.CURVE.items()}
        self.assertIsNone(rmd.interp_words(flat, 0.4))

    def test_kappa(self):
        self.assertEqual(rmd.kappa([0, 0.5, 1, 1], [0, 0.5, 1, 1]), 1)
        self.assertEqual(rmd.kappa([0, 0, 1, 1], [0, 1, 0, 1]), 0)
        self.assertLess(rmd.kappa([0, 1], [1, 0]), 0)

    def test_answers_with_thinking_and_fences_still_parse(self):
        self.assertEqual(rmd.parse_json('<think>{"no": 1}</think>Sure:\n```json\n{"a": [1, 2]}\n```'), {"a": [1, 2]})
        with self.assertRaises(ValueError):
            rmd.parse_json("no json here")


class TestReference(Dir):
    def test_report_rebuilds_the_published_table(self):
        """The README's eleven-paper table must follow from the per-paper results in examples/."""
        (self.d / "papers").mkdir()
        for p in (REFERENCE / "papers").iterdir():
            (self.d / "papers" / p.name).mkdir()
            (self.d / "papers" / p.name / "result.json").write_bytes((p / "result.json").read_bytes())
        for f in ("labels.json", "run_config.json"):
            (self.d / f).write_bytes((REFERENCE / f).read_bytes())
        with mock.patch.object(rmd, "plot"):
            quiet(rmd.main, ["report", "--out", str(self.d)])
        self.assertEqual((self.d / "results.md").read_text(encoding="utf-8"),
                         (REFERENCE / "results.md").read_text(encoding="utf-8"))

    def test_plots_are_written(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")
        paper = self.mock_run()
        self.assertGreater((self.d / "rmd_bench_curves.png").stat().st_size, 10000)
        quiet(rmd.main, ["validate", str(paper), "--out", str(self.d / "v"), "--judge", "mock"])
        self.assertTrue((self.d / "v" / "validate" / "validate_mock.png").exists())


class TestRuns(Dir):
    def test_status_and_a_rerun_that_asks_nothing(self):
        self.mock_run()
        self.assertIn("rebuilds:24/24 graded:24/24 DONE", quiet(rmd.main, ["status", "--out", str(self.d)]))
        with mock.patch.object(rmd, "mock_answer", side_effect=AssertionError("asked again")):
            self.mock_run()

    def test_validate_against_itself_is_perfect(self):
        paper = self.mock_run()
        # the mock judge answers from the prompt, so the same prompts give the same grades
        quiet(rmd.main, ["validate", str(paper), "--out", str(self.d / "v"), "--judge", "mock"])
        r = json.loads((self.d / "v" / "validate" / "validate_mock.json").read_text())["sample_paper"]
        self.assertEqual((r["kappa"], r["exact_agreement"], r["mean_abs_doc_d_diff"], r["docs"]), (1.0, 1.0, 0.0, 24))

    def test_queue_backend_stops_and_resumes(self):
        args = ["run", str(PAPER), "--out", str(self.d), "--decoder", "queue", "--judge", "queue"]
        for _ in range(6):   # rubric, briefs, rebuilds, grades
            quiet(rmd.main, args)
            pending = self.d / "_queue" / "PENDING.txt"
            if not pending.exists():
                break
            for job in pending.read_text().split():
                prompt = (self.d / "_queue" / f"{job}.md").read_text(encoding="utf-8")
                prompt = prompt.split("=== PROMPT ===\n", 1)[1].rsplit("\n=== END OF PROMPT ===", 1)[0]
                (self.d / "_calls").mkdir(exist_ok=True)
                (self.d / "_calls" / f"{job}.txt").write_text(rmd.mock_answer(prompt), encoding="utf-8")
        self.assertTrue((self.d / "papers" / "sample_paper" / "result.json").exists())
        self.assertFalse(pending.exists())


class Server(http.server.BaseHTTPRequestHandler):
    """Answers from the class's `script`, a list of (status, body), and keeps what it was sent."""
    script, seen = [], []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Server.seen.append((self.path, dict(self.headers), body))
        status, out = Server.script.pop(0)
        out = json.dumps(out).encode()
        self.send_response(status)
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def chat(text, finish="stop"):
    return 200, dict(choices=[dict(message=dict(content=text), finish_reason=finish)], usage=dict(prompt_tokens=5, completion_tokens=7))


class TestHTTPBackends(Dir):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        super().setUp()
        Server.script, Server.seen = [], []
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy") and "API_KEY" not in k}
        env.update(LMSTUDIO_URL=self.url + "/v1", ANTHROPIC_BASE_URL=self.url)
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def ask(self, spec, script, check=None, **k):
        Server.script = list(script)
        b, out = rmd.Backend(spec, str(self.d), **k), []
        quiet(lambda: out.append(b.call("job", "a prompt", 100, check=check)))
        return out[0]

    def test_openai_style_answer_is_cached(self):
        spec = f"openai:some-model@{self.url}/v1"
        self.assertEqual(self.ask(spec, [chat("hello")]), "hello")
        self.assertEqual(self.ask(spec, []), "hello")   # nothing left to answer with, so it came from the cache
        (path, _, body), = Server.seen
        self.assertEqual((path, body["model"], body["max_tokens"]), ("/v1/chat/completions", "some-model", 100))

    def test_lmstudio_thinking_off(self):
        self.ask("lmstudio:m", [chat("hi")], reasoning_effort="none")
        self.assertEqual(Server.seen[0][2]["chat_template_kwargs"], {"enable_thinking": False})

    def test_anthropic(self):
        ok = 200, dict(content=[dict(type="text", text="hi")], stop_reason="end_turn", usage={})
        self.assertEqual(self.ask("anthropic:m", [ok]), "hi")
        self.assertEqual(Server.seen[0][0], "/v1/messages")

    def test_an_answer_lost_to_thinking_gets_more_room(self):
        self.assertEqual(self.ask("lmstudio:m", [chat("<think>hmm</think>", "length"), chat("done")]), "done")
        self.assertEqual([b["max_tokens"] for _, _, b in Server.seen], [100, 200])

    def test_unusable_answers_are_never_cached(self):
        with self.assertRaises(rmd.AnswerError):
            self.ask("lmstudio:m", [chat("no")] * 3, check=lambda a: a == "yes")
        self.assertFalse((self.d / "_calls" / "job.txt").exists())
        self.assertEqual(self.ask("lmstudio:m", [chat("yes")], check=lambda a: a == "yes"), "yes")

    def test_a_refused_request_is_not_repeated(self):
        with self.assertRaisesRegex(rmd.AnswerError, "refused the request .400."):
            self.ask("lmstudio:m", [(400, dict(error="no such model"))])
        self.assertEqual(len(Server.seen), 1)

    def test_a_busy_server_is_tried_again(self):
        with mock.patch.object(rmd.time, "sleep") as nap:
            self.assertEqual(self.ask("lmstudio:m", [(429, {}), (503, {}), chat("ok")]), "ok")
        self.assertEqual(nap.call_count, 2)

    def test_a_failed_paper_makes_the_run_fail(self):
        Server.script = [(400, dict(error="nope"))] * 50
        with self.assertRaises(SystemExit) as e:
            quiet(rmd.main, ["run", str(PAPER), "--out", str(self.d), "--decoder", "lmstudio:m", "--judge", "mock"])
        self.assertEqual(e.exception.code, 1)

    def test_unknown_backend(self):
        with self.assertRaises(SystemExit):
            rmd.Backend("gpt:oops", str(self.d))


if __name__ == "__main__":
    unittest.main()
