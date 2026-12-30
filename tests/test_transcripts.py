"""Log readers, on made-up log lines: what counts as the person's words, and what is left out."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from thoughtgauge import share, transcripts  # noqa: E402


class Logs(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = Path(d.name)
        self.n = 0

    def write(self, path, rows):
        p = self.d / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows), encoding="utf-8")
        return str(p)

    def cc(self, kind, content, **k):
        """One Claude Code log line."""
        self.n += 1
        return dict(type=kind, uuid=f"u{self.n}", sessionId="s", timestamp=f"2026-01-01T10:00:{self.n:02d}Z",
                    message=dict(role=kind, id=f"m{self.n}", content=content), **k)


class TestClaudeCode(Logs):
    def test_only_the_persons_messages_count(self):
        said = self.cc("user", "Plot the residuals against time.", origin=dict(kind="human"))
        p = self.write("a.jsonl", [
            said, said,   # a repeated line is read once
            self.cc("user", [dict(type="tool_result", content="42")]),
            self.cc("user", "injected note", isMeta=True),
            self.cc("user", "from a subagent", isSidechain=True),
            self.cc("assistant", [dict(type="text", text="Here is the plot.")]),
            self.cc("assistant", "overloaded", isApiErrorMessage=True),
            self.cc("user", "a job finished", origin=dict(kind="task")),
            "{ not json",
        ])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rows = transcripts.read_claude_code([p])
        self.assertIn("skipped 1 unreadable", err.getvalue())
        self.assertEqual([r.get("text", "MARK " + r.get("_mark", "")) for r in rows],
                         ["Plot the residuals against time.", "Here is the plot.", "MARK task"])

    def test_a_message_sent_while_the_model_works_counts(self):
        row = dict(type="attachment", uuid="q", sessionId="s", timestamp="2026-01-01T10:00:00Z",
                   attachment=dict(type="queued_command", prompt="Use a log scale instead."))
        rows = transcripts.read_claude_code([self.write("a.jsonl", [row])])
        self.assertEqual([(r["kind"], r["sub"]) for r in rows], [("typed", "sent_mid_turn")])

    def test_kinds_of_user_text(self):
        def kinds(raw):
            return [(r["kind"], r["text"]) for r in transcripts.user_rows("T", "s", "0", raw)]
        self.assertEqual(kinds("ok, go ahead"), [("approval", "ok, go ahead")])
        self.assertEqual(kinds("<system-reminder>be brief</system-reminder>Fit a line to it"), [("typed", "Fit a line to it")])
        self.assertEqual(kinds('Explain this\n<pasted_content id="1">x = 1</pasted_content>'),
                         [("pasted", "x = 1"), ("typed", "Explain this")])
        self.assertEqual(kinds("<command-name>/fix</command-name><command-args>the axis labels please</command-args>"),
                         [("typed", "the axis labels please")])
        self.assertEqual(kinds("[Request interrupted by user]"), [])
        (r,) = transcripts.user_rows("T", "s", "0", "[Artifact comment sent to Claude]\n=== BEGIN ARTIFACT COMMENT ab ===\n"
                                                    "> Make this shorter\n=== END ARTIFACT COMMENT ab ===")
        self.assertEqual((r["sub"], r["text"]), ("artifact_comment", "Make this shorter"))

    def test_secrets_are_replaced_in_every_row(self):
        # Built from parts so that this file holds nothing that looks like a key.
        fakes = ["gh" + "p_" + "a1" * 12, "AK" + "IA" + "ABCD" * 4, "pass" + "word: " + "hunter2222", "10.0.0" + ".7",
                 "https://bob:" + "s3cret@" + "example.org/x"]
        rows = transcripts.read_claude_code([self.write("a.jsonl", [
            self.cc("user", "Use " + " and ".join(fakes) + " for the test run"),
            self.cc("assistant", [dict(type="text", text="I used " + fakes[0])])])])
        text = " ".join(r["text"] for r in rows)
        for secret in ("a1a1a1", "ABCDABCD", "hunter2222", "10.0.0.7", "s3cret"):
            self.assertNotIn(secret, text)
        self.assertIn("for the test run", text)

    def test_files_flag_adds_written_text(self):
        call = dict(type="tool_use", id="t", name="Write", input=dict(file_path="/w/a.py", content="print(1)"))
        p = self.write("a.jsonl", [self.cc("user", "Write it to a file"), self.cc("assistant", [call])])
        self.assertEqual([r.get("sub") for r in transcripts.read_any([p]) if r["role"] == "assistant"], [])
        self.assertEqual([r["text"] for r in transcripts.read_any([p], files=True) if r["role"] == "assistant"], ["print(1)"])


class TestCodex(Logs):
    def msg(self, role, text, **k):
        self.n += 1
        return dict(type="response_item", timestamp=f"2026-01-01T10:00:{self.n:02d}Z",
                    payload=dict(type="message", role=role, content=[dict(type="input_text", text=text)]), **k)

    def log(self):
        return self.write(".codex/sessions/2026/one.jsonl", [
            dict(type="session_meta", payload=dict(id="x")),
            self.msg("user", "# AGENTS.md instructions\nrun the tests"),
            self.msg("user", "<environment_context>cwd</environment_context>"),
            self.msg("user", "Estimate the pump leak rate from the pressure log."),
            self.msg("user", "Estimate the pump leak rate from the pressure log."),   # Codex logs some messages twice
            self.msg("assistant", "The leak rate is 0.2 mbar per hour, from a straight-line fit."),
            self.msg("developer", "hidden"),
            "{ not json",
        ])

    def test_reader(self):
        rows = transcripts.read_any([self.log()])
        self.assertEqual([(r["tool"], r["role"], r["text"]) for r in rows], [
            ("Codex", "user", "Estimate the pump leak rate from the pressure log."),
            ("Codex", "assistant", "The leak rate is 0.2 mbar per hour, from a straight-line fit.")])

    def test_share_reads_a_codex_log(self):
        with contextlib.redirect_stdout(io.StringIO()) as o:
            share.main([self.log(), "--json"])
        r = json.loads(o.getvalue())
        self.assertEqual((r["session"], r["turns"], r["typed_words"]), ("one", 1, 9))
        self.assertGreater(r["reading"], 0)


class TestReplayWrites(Logs):
    def test_edits_are_replayed_in_order(self):
        def call(name, **a):
            return self.cc("assistant", [dict(type="tool_use", id=f"t{self.n}", name=name, input=a)])
        p = self.write("a.jsonl", [
            call("Write", file_path="/w/a.py", content="x = 1\ny = 2"),
            call("Edit", file_path="/w/a.py", old_string="y = 2", new_string="y = 3"),
            call("MultiEdit", file_path="/w/a.py", edits=[dict(old_string="x = 1", new_string="x = 5"),
                                                         dict(old_string="y = 3", new_string="y = 4")]),
            call("Edit", file_path="/w/old.py", old_string="was there before", new_string="z = 0"),
            call("Write", file_path="/tmp/scratch.py", content="throwaway"),
            call("Bash", command="ls"),
        ])
        self.assertEqual(transcripts.replay_writes([p]), {"/w/a.py": "x = 5\ny = 4", "/w/old.py": "z = 0"})


class TestControls(unittest.TestCase):
    def test_control_prompt_comes_from_another_session(self):
        turns = [dict(id=f"T|{s}|{i}", human=f"{s}{i}") for s in "ab" for i in range(3)]
        for t in transcripts.add_controls(turns):
            self.assertNotEqual(t["shuffled_human"][0], t["human"][0])


if __name__ == "__main__":
    unittest.main()
