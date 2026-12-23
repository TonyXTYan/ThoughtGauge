"""Character n-gram surprisal, PMI and KL: the neural scorer's measures with no model download.

Model: interpolated Witten-Bell character model, orders 0..K, base 1/V. Prior counts come
from the assistant replies in the scoring set, leaving out the scored turn's own session
(leave-one-session-out), so the model starts with a crude 'AI style' prior; then it adapts
online to the text it reads (context, prompt) like a compressor, but exposes the full
predictive distribution at each character, so conditional surprisal, PMI and KL follow.

Fields per turn (bits), same names as pmi.py:
  S_cp = S(r | c, p)  S_c = S(r | c)  S_cq = S(r | c, p~)  S_p = S(p | c)
  pmi = S_c - S_cp    pmi_net = S_cq - S_cp    KL_c, KL_q over the first KLN reply characters
A character model sees spelling and phrasing, not meaning, so its PMI mostly counts shared
words. Use it as a floor and a sanity check on the neural numbers. Needs numpy.
"""
import collections
import json
import math
import os
import sys
from multiprocessing import Pool

try:
    import numpy as np
except ImportError:   # only the KL columns need it; `thoughtgauge share` does not
    np = None

from .text import fmt

K = 5
V = 512
KLN = int(os.environ.get("KLN", 1500))


def count_text(txt, C):
    for i in range(len(txt)):
        x = txt[i]
        for k in range(K + 1):
            if i - k < 0:
                break
            C[txt[i - k:i]][x] += 1


def session_key(r):
    return "|".join(r["id"].split("|")[:2])


def load_bg(rows):
    """Global and per-session reply counts from the scoring set's own replies."""
    G = collections.defaultdict(collections.Counter)
    per = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    seen = set()
    for r in rows:
        t = (r.get("reply") or "").strip()
        if not t or t in seen:
            continue
        seen.add(t)
        count_text(t, G)
        count_text(t, per[session_key(r)])
    return G, per


class Model:
    """background B (dict ctx->Counter, with totals/types) plus an online overlay O"""

    def __init__(self, B, Bn, Bt):
        self.B, self.Bn, self.Bt = B, Bn, Bt
        self.O = collections.defaultdict(collections.Counter)
        self.On = collections.Counter()
        self.Ot = collections.Counter()   # new types not in B

    def cnt(self, h, x):
        b = self.B.get(h)
        return (b.get(x, 0) if b else 0) + self.O[h][x] if h in self.O else (b.get(x, 0) if b else 0)

    def prob(self, hist, x):
        p = 1.0 / V
        for k in range(0, K + 1):
            if k > len(hist):
                break
            h = hist[len(hist) - k:] if k else ""
            n = self.Bn.get(h, 0) + self.On.get(h, 0)
            if n == 0:
                break   # longer contexts unseen too
            T = self.Bt.get(h, 0) + self.Ot.get(h, 0)
            c = self.cnt(h, x)
            p = (c + T * p) / (n + T)
        return p

    def dist(self, hist, alpha, idx):
        p = np.full(len(alpha), 1.0 / V)
        for k in range(0, K + 1):
            if k > len(hist):
                break
            h = hist[len(hist) - k:] if k else ""
            n = self.Bn.get(h, 0) + self.On.get(h, 0)
            if n == 0:
                break
            T = self.Bt.get(h, 0) + self.Ot.get(h, 0)
            c = np.zeros(len(alpha))
            b = self.B.get(h)
            if b:
                for x, v in b.items():
                    j = idx.get(x)
                    if j is not None:
                        c[j] += v
            if h in self.O:
                for x, v in self.O[h].items():
                    j = idx.get(x)
                    if j is not None:
                        c[j] += v
            p = (c + T * p) / (n + T)
        return p

    def update(self, hist, x):
        for k in range(0, K + 1):
            if k > len(hist):
                break
            h = hist[len(hist) - k:] if k else ""
            b = self.B.get(h)
            if self.O[h][x] == 0 and not (b and b.get(x, 0) > 0):
                self.Ot[h] += 1
            self.O[h][x] += 1
            self.On[h] += 1

    def read(self, text, hist=""):
        for x in text:
            self.update(hist[-K:], x)
            hist += x
        return hist


def bg_for(G, own):
    B = {}
    for h, c in G.items():
        o = own.get(h)
        if o:
            d = {x: v - o.get(x, 0) for x, v in c.items() if v - o.get(x, 0) > 0}
        else:
            d = c
        if d:
            B[h] = d
    Bn = {h: sum(d.values()) for h, d in B.items()}
    Bt = {h: len(d) for h, d in B.items()}
    return B, Bn, Bt


def score_session(args):
    key, rows = args
    global KLN
    G, per, nobg, KLN = GLOBAL
    B, Bn, Bt = bg_for(G, per.get(key, {})) if not nobg else ({}, {}, {})
    alpha = sorted({x for d in B.values() for x in d} | {x for r in rows for x in r["reply"] + r["human"] + r["context"]})
    idx = {x: i for i, x in enumerate(alpha)}
    out = []
    for r in rows:
        reply = " " + r["reply"].strip()
        pres = [fmt(r["context"], r["human"]), fmt(r["context"], ""), fmt(r["context"], r["shuffled_human"])]
        ms, hs = [], []
        for pre in pres:
            m = Model(B, Bn, Bt)
            hs.append(m.read(pre))
            ms.append(m)
        S = [0.0, 0.0, 0.0]
        KL = [0.0, 0.0, 0.0]
        for i, x in enumerate(reply):
            if i < KLN:
                d = [m.dist(h[-K:], alpha, idx) for m, h in zip(ms, hs)]
                d = [v / v.sum() for v in d]   # renormalise over the alphabet actually in play
                for k in (1, 2):
                    KL[k] += float(np.sum(d[0] * np.log2(d[0] / d[k])))
            for k, (m, h) in enumerate(zip(ms, hs)):
                S[k] += -math.log2(m.prob(h[-K:], x))
                m.update(h[-K:], x)
                hs[k] = h[-(K + 1):] + x if len(h) > 64 else h + x
        head = (r["context"].strip() + "\n\nUser:") if r["context"].strip() else "User:"
        m = Model(B, Bn, Bt)
        h = m.read(head)
        sp = 0.0
        for x in " " + r["human"].strip():
            sp += -math.log2(m.prob(h[-K:], x))
            m.update(h[-K:], x)
            h = h[-(K + 1):] + x
        s_cp, s_c, s_cq = S
        n_kl = min(KLN, len(reply))
        out.append({"id": r["id"], "surface": r.get("surface"), "reply_chars": len(reply), "prompt_chars": len(r["human"]),
                    "S_cp": s_cp, "S_c": s_c, "S_cq": s_cq, "S_p": sp,
                    "KL_c": KL[1], "KL_q": KL[2], "KL_chars": n_kl,
                    "pmi": s_c - s_cp, "pmi_net": s_cq - s_cp})
        print(key, len(out), "/", len(rows), file=sys.stderr, flush=True)
    return out


def init(g):
    global GLOBAL
    GLOBAL = g


def main(argv=None):
    import argparse
    global KLN
    ap = argparse.ArgumentParser(prog="thoughtgauge ngram", description="Character n-gram surprisal/PMI per turn.")
    ap.add_argument("--data", required=True, help="scoring set JSONL (thoughtgauge extract)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-background", action="store_true", help="start every turn from an empty model")
    ap.add_argument("--kl-chars", type=int, default=KLN)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    KLN = a.kl_chars
    if np is None:
        ap.error("needs numpy: pip install 'thoughtgauge[ngram]'")
    rows = [json.loads(l) for l in open(a.data)]
    if a.limit:
        rows = rows[: a.limit]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[session_key(r)].append(r)
    if a.no_background:
        G, per = {}, {}
    else:
        G, per = load_bg(rows)
        G = {h: dict(c) for h, c in G.items()}
        per = {k: {h: dict(c) for h, c in v.items()} for k, v in per.items()}
    with Pool(max(1, min(a.workers, len(groups))), initializer=init, initargs=((G, per, a.no_background, KLN),)) as pool:
        res = pool.map(score_session, list(groups.items()))
    with open(a.out, "w") as f:
        for out in res:
            for o in out:
                f.write(json.dumps(o) + "\n")


if __name__ == "__main__":
    main()
