"""One session log in, an estimate of how much of the wording in its output your words predict out. No API calls.

The result is a heuristic: predictive information relative to one scorer and its control
prompts. It is not a bound on what your words caused, and it follows wording, not ideas (see "The
rewording test, failed" in the README).

For turn t let c be the conversation so far, p what you typed, r the reply, p~ a made-up
prompt of the same length, and S(.) surprisal in bits under a frozen scorer q.

Low end.  If q is a consistent joint model,
              S(r|c) - S(r|c,p) = S(p|c) - S(p|c,r) <= S(p|c),
          so the credit q gives never exceeds the bits q says you typed. Two baselines are used, no
          prompt and p~, and the lower credit counts: the second removes what any prompt would have
          earned, the first stops a wrong prompt that merely confuses the scorer from flattering you.
High end. sum S(p|c) over the output's sum S(r|c,p~), as if every bit you typed were new and used,
          times STRETCH: a stronger scorer predicts the model's prose better than it predicts you, and
          this factor made the range hold for a 27B model's readings on real sessions (see the README).
Noise.    K made-up prompts per turn differ among themselves by chance with variance s^2; your own
          prompt carries the same luck, so the summed credit has variance sum s^2 (1 + 1/K). The low
          end is lowered by 1.645 standard deviations.

Why it is no bound. Let P be the model that really wrote the reply. On average (c left out)
    E_P[S(r) - S(r|p)] = I_P(r;p) + D(P(r) || q(r)) - E_p D(P(r|p) || q(r|p)).
The first term is the information your words really carried. The last lowers the reading, as when an
idea is reworded past recognition. The middle one raises it: when q expects the reply only after your
prompt, but the model would have written it anyway, you are credited for nothing. Both errors vanish
if q is the model that wrote the reply. test_basic.py holds a case with zero true influence that
reads 29 %.

Also outside the range: what you gave other than typed words (files, images, pasted text, or judgement
such as picking one of two answers, which counts only as the few bits of the word you typed). Replies
to no typed turn, and the part of a long reply that the scorer does not read, count as the model's.
"""
import argparse
import collections
import glob
import hashlib
import json
import math
import os
import random
import sys

from . import ngram, pmi
from .ratios import split_pasted
from .text import HERE, fmt
from .transcripts import read_any, to_turns

DEFAULT_MODEL = None             # None = the character model; name a language model here to change the default gauge
CONTROLS = 3
Z = 1.645
STRETCH = {"ngram": 2.0, "model": 1.5}   # fitted Dec 2026 against Qwen3.8 27B
CONTEXT_CHARS = 6000
OWN_WORDS = ("artifact_comment", "voice_transcript")   # rows the readers file apart, but the person's own words
MAX_REPLY = 12000                # characters scored per reply; the rest counts as the model's
SEARCH = ["~/.claude/projects/**/*.jsonl", "~/.codex/sessions/**/*.jsonl"]


# ---------------------------------------------------------------- control prompts
def bank():
    with open(os.path.join(HERE, "data", "control_prompts.txt"), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def controls(turn, k=CONTROLS, lines=None):
    """k made-up prompts about as long as the person's, the same ones every time for a given turn."""
    lines = lines or bank()
    n = len(turn["human"])
    rng = random.Random(hashlib.sha256(turn["human"].encode()).hexdigest())
    out = []
    for _ in range(k):
        s = " ".join(rng.sample(lines, len(lines)))
        s = (s + " ") * (n // len(s) + 1)
        end = s.find(" ", n)
        out.append(s[:end if end > 0 else n].strip())
    return out


# ---------------------------------------------------------------- gauges
# A gauge takes a turn and returns bits: own S(r|c,p), none S(r|c), ctrl [S(r|c,p~)...], typed S(p|c),
# and seen, the fraction of the reply it read.
class NgramGauge:
    """Character n-gram model that starts empty and learns from the conversation. Sees spelling, not meaning."""
    name, stretch = "ngram", STRETCH["ngram"]

    class _Model(ngram.Model):
        """ngram.Model whose updates can be rolled back, so the conversation is read once per turn."""

        def __init__(self):
            super().__init__({}, {}, {})
            self.log = None

        def update(self, hist, x):
            for k in range(min(ngram.K, len(hist)) + 1):
                h = hist[len(hist) - k:] if k else ""
                new = self.O[h][x] == 0
                self.O[h][x] += 1
                self.On[h] += 1
                self.Ot[h] += new
                if self.log is not None:
                    self.log.append((h, x, new))

        def rollback(self):
            for h, x, new in self.log:
                self.O[h][x] -= 1
                self.On[h] -= 1
                self.Ot[h] -= new
            self.log = None

        def bits(self, text, hist):
            s = 0.0
            for x in text:
                h = hist[-ngram.K:]
                s -= math.log2(self.prob(h, x))
                self.update(h, x)
                hist = h + x
            return s

    def __call__(self, turn):
        m = self._Model()
        c = turn["context"].strip()
        head = (c + "\n\n" if c else "") + "User:"
        m.read(head)
        reply = " " + turn["reply"].strip()

        def cond(prompt, score_prompt=False):
            m.log = []
            typed = " " + prompt.strip()
            sp = m.bits(typed, head) if score_prompt else 0.0
            if not score_prompt:
                m.read(typed, head)
            tail = "\n\nAssistant:"
            s = m.bits(reply, m.read(tail, (head + typed)[-ngram.K:]))
            m.rollback()
            return s, sp

        own, typed = cond(turn["human"], True)
        return dict(own=own, typed=typed, none=cond("")[0], ctrl=[cond(q)[0] for q in turn["controls"]], seen=1.0)


class LMGauge:
    """A local language model through pmi.py. lm: anything with that module's TorchLM/MlxLM interface."""
    stretch = STRETCH["model"]

    def __init__(self, lm, name, max_ctx=4096):
        self.lm, self.name, self.max_ctx = lm, name, max_ctx

    def __call__(self, turn):
        c, reply = turn["context"], " " + turn["reply"].strip()
        S, _, n = pmi.run_turn(self.lm, [fmt(c, p) for p in [turn["human"], ""] + turn["controls"]], reply,
                               self.max_ctx, kl=False)
        head = (c.strip() + "\n\nUser:") if c.strip() else "User:"
        typed = " " + turn["human"].strip()
        (sp,), _, k = pmi.run_turn(self.lm, [head], typed, self.max_ctx, kl=False)
        return dict(own=S[0], none=S[1], ctrl=S[2:], typed=sp * len(pmi.encode(self.lm, typed)) / max(1, k),
                    seen=n / max(1, len(pmi.encode(self.lm, reply))))


# ---------------------------------------------------------------- log -> turns -> share
def split_rows(rows):
    """Take code blocks, logs, quotes and links out of typed rows, and put everything pasted in a run of
    user messages before the first of them, so that the run stays one turn. Rows come back in time order."""
    by, out = collections.defaultdict(list), []
    for r in rows:
        by[r["session_id"]].append(r)
    for rs in by.values():
        typed, given = [], []
        for r in sorted(rs, key=lambda r: r["ts"]) + [None]:
            if r and r.get("role") == "user":
                if r.get("sub") in OWN_WORDS:
                    r = dict(r, kind="typed")
                own, pasted = split_pasted(r["text"]) if r["kind"] == "typed" else (
                    (r["text"], "") if r["kind"] == "approval" else ("", r["text"]))
                if own:
                    typed.append(dict(r, text=own))
                if pasted:
                    given.append(dict(r, kind="pasted", text=pasted))
                continue
            first = min((x["ts"] for x in typed + given), default="")
            out += [dict(x, ts=first) for x in given] + typed
            typed, given = [], []
            if r:
                out.append(r)
    return out


def session_turns(rows, k=CONTROLS):
    """{session: (turns with controls, characters of output in the whole session)}

    A session with output but no typed words is kept, with no turns: all of it is the model's."""
    lines = bank()
    total = collections.Counter()
    for r in rows:
        if "_mark" not in r and r["role"] == "assistant":
            total[r["session_id"]] += len(r["text"])
    out = {s: ([], n) for s, n in total.items()}
    for t in to_turns(split_rows(rows), CONTEXT_CHARS, 1, MAX_REPLY, pasted_as_context=True):
        t["controls"] = controls(t, k, lines)
        if t["reply"]:
            out[t["session"]][0].append(t)
    return out


def combine(turns, scores, out_chars):
    """Sum per-turn bits into one session's numbers."""
    net = raw = var = typed = out = 0.0
    for t, s in zip(turns, scores):
        k = len(s["ctrl"])
        mean = sum(s["ctrl"]) / k
        raw += s["none"] - s["own"]
        net += mean - s["own"]
        var += sum((x - mean) ** 2 for x in s["ctrl"]) / max(1, k - 1) * (1 + 1 / k)
        typed += s["typed"]
        # what the scorer did not read costs bits at the rate of what it did
        out += mean / s["seen"] * max(1.0, t.get("reply_chars", len(t["reply"])) / max(1, len(t["reply"])))
    in_turns = sum(t.get("reply_chars", len(t["reply"])) for t in turns)
    out *= max(1.0, out_chars / max(1, in_turns))
    return dict(turns=len(turns), typed_words=sum(len(t["human"].split()) for t in turns), output_chars=out_chars,
                net_bits=net, raw_bits=raw, var=var, typed_bits=typed, output_bits=out)


def pool(parts):
    """Several sessions as one. Output of sessions with no typed words costs bits at the others' rate."""
    c = {k: sum(p[k] for p in parts) for k in parts[0]}
    scored = sum(p["output_chars"] for p in parts if p["turns"])
    c["output_bits"] *= c["output_chars"] / scored if scored else 1
    return c


def share(c, stretch=1.0):
    """{reading, low, high} as fractions of the output, an estimate and not a bound; valid=False if the
    gauge credits more bits than were typed, which a consistent model cannot do."""
    credit, out = min(c["net_bits"], c["raw_bits"]), max(c["output_bits"], 1e-9)
    lo, hi = max(0.0, credit - Z * math.sqrt(c["var"])) / out, c["typed_bits"] / out
    return dict(reading=max(0.0, credit) / out, low=lo, high=min(1.0, hi * stretch), valid=bool(credit / out <= hi))


def pct(x):
    p = 100 * x
    return "0%" if p < 0.05 else f"{p:.1f}%" if p < 9.95 else f"{p:.0f}%"


def newest():
    fs = [f for pat in SEARCH for f in glob.glob(os.path.expanduser(pat), recursive=True)
          if not os.path.basename(f).startswith("agent-")]
    return [max(fs, key=os.path.getmtime)] if fs else []


def _score(args):
    gauge, turn = args
    return gauge(turn)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="thoughtgauge share",
                                 description="Estimate how much of the wording in an AI session's output your words predict. Runs locally. "
                                             "A heuristic relative to the chosen gauge, not a bound. It follows "
                                             "wording and does not measure ideas or thought.")
    ap.add_argument("logs", nargs="*", help="session .jsonl files or folders (default: your newest Claude Code or Codex session)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="score with this local language model instead of the character model")
    ap.add_argument("--backend", choices=["mlx", "torch"], default="mlx" if sys.platform == "darwin" else "torch")
    ap.add_argument("--store", help="model folder root for mlx (default ~/.lmstudio/models)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"], help="torch only")
    ap.add_argument("--files", action="store_true", help="count text written to files as output too (Claude Code)")
    ap.add_argument("--controls", type=int, default=CONTROLS, help="made-up prompts per turn (at least 2)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="character model only")
    ap.add_argument("--json", action="store_true", help="one JSON line per session, numbers only, for keeping a log")
    a = ap.parse_args(argv)
    if a.controls < 2:
        ap.error("--controls must be at least 2, or there is no error range")
    paths = []
    for p in a.logs or newest():
        if not os.path.exists(p):
            ap.error(f"no such file or folder: {p}")
        paths += sorted(glob.glob(os.path.join(p, "**", "*.jsonl"), recursive=True)) if os.path.isdir(p) else [p]
    if not paths:
        ap.error("no session log found; give one as an argument")
    rows = read_any(paths, files=a.files)
    sessions = session_turns(rows, a.controls)
    if not sessions:
        ap.error("no replies found in " + ", ".join(paths))
    jobs = [(s, t) for s, (ts, _) in sessions.items() for t in ts]
    if a.model:
        lm = (pmi.MlxLM(a.model, a.dtype, a.store) if a.backend == "mlx" else pmi.TorchLM(a.model, a.dtype))
        gauge, scores = LMGauge(lm, a.model), []
        for i, (_, t) in enumerate(jobs):
            scores.append(gauge(t))
            print(f"\r{i + 1}/{len(jobs)} turns", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
    else:
        gauge = NgramGauge()
        n = max(1, min(a.workers, len(jobs)))
        if n > 1 and len(jobs) > 3:
            from multiprocessing import Pool
            with Pool(n) as pl:
                scores = pl.map(_score, [(gauge, t) for _, t in jobs], chunksize=1)
        else:
            scores = [gauge(t) for _, t in jobs]
    by = collections.defaultdict(list)
    for (s, _), x in zip(jobs, scores):
        by[s].append(x)
    parts = {s: combine(ts, by[s], n) for s, (ts, n) in sessions.items()}
    if a.json:
        last = {r["session_id"]: r["ts"] for r in sorted(rows, key=lambda r: r["ts"]) if "_mark" not in r}
        for s, c in parts.items():
            print(json.dumps(dict(session=s, ts=last[s], gauge=gauge.name, files=a.files,
                                  **{k: v if isinstance(v, bool) else round(v, 5) for k, v in share(c, gauge.stretch).items()}, turns=c["turns"],
                                  typed_words=c["typed_words"], output_chars=c["output_chars"])))
        return 0
    report(parts, gauge, a.files)
    return 0


def report(parts, gauge, files):
    if len(parts) > 1:
        print(f"{'session':10}{'turns':>6}{'typed words':>13}{'low':>10}{'high':>9}")
        for s, c in parts.items():
            r = share(c, gauge.stretch)
            print(f"{s[:8]:10}{c['turns']:6}{c['typed_words']:13}{pct(r['low']):>10}{pct(r['high']):>9}"
                  + ("" if r["valid"] else "  gauge unreliable here"))
        print()
    c = pool(list(parts.values()))
    r = share(c, gauge.stretch)
    what = "replies and files" if files else "replies"
    print(f"Estimated share of the wording in the {what} that your words predict: {pct(r['low'])} to {pct(r['high'])}.")
    print("  An estimate by one gauge, not a guarantee: it can credit you for text the model would have written anyway.")
    print("  It follows wording and does not measure ideas: see the failed rewording test in the README.")
    print(f"  You typed {c['typed_words']:,} words in {c['turns']} turns; the output is {c['output_chars']:,} characters.")
    print(f"  Gauge: {gauge.name}, best reading {pct(r['reading'])}.")
    if not r["valid"]:
        print("  Do not trust this one: the gauge credits you with more than you typed. Try another model.")
    if gauge.name == "ngram":
        print("  This gauge compares spelling, so it can miss your point when the model puts it in other words.")
        print("  A local language model usually reads higher and narrows the range, but follows wording too: --model NAME")


if __name__ == "__main__":
    sys.exit(main())
