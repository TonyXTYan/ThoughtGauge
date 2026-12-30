"""Normalised compression distance between your prompt and the reply.

  NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y)),  C = lzma bits after the background

Per turn (fields as in the Dec 2026 audit):
  ncd_p   NCD(reply, your prompt)
  ncd_q   NCD(reply, a prompt from another session)   wrong-prompt control
  ncd_c   NCD(reply, the earlier conversation)        None when there is none
  ncd_gain = ncd_q - ncd_p   how much closer the reply is to your words than to anyone's

Values near 1 mean the compressor finds nothing shared. Short prompts against long replies
always sit near 1, so read ncd_gain and compare across turns, not the raw value.
Incremental compressed sizes can be zero or negative due to compression-size
quantisation; when the maximum individual cost is nonpositive, NCD is undefined
and emitted as None (JSON null), rather than an invented distance or a batch error.
This module is a clean re-implementation: the audit's own NCD script was not kept, and
its exact concatenation order may have differed.
"""
import json
import sys

from .text import cond_bits


def ncd(x, y, bg_path=None):
    if not x.strip() or not y.strip():
        return None
    cx, cy = cond_bits(x, bg_path), cond_bits(y, bg_path)
    denominator = max(cx, cy)
    if denominator <= 0:
        return None
    cxy = min(cond_bits(x + "\n\n" + y, bg_path), cond_bits(y + "\n\n" + x, bg_path))
    return (cxy - min(cx, cy)) / denominator


def score_turn(r, bg_path=None):
    reply = r["reply"]
    p = ncd(reply, r["human"], bg_path)
    q = ncd(reply, r.get("shuffled_human", ""), bg_path)
    return {"id": r["id"], "surface": r.get("surface"), "ncd_p": p, "ncd_q": q,
            "ncd_c": ncd(reply, r.get("context", ""), bg_path),
            "ncd_gain": (q - p) if p is not None and q is not None else None}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="thoughtgauge ncd", description="NCD per turn of a scoring set.")
    ap.add_argument("--data", required=True, help="scoring set JSONL (thoughtgauge extract)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--background", help="background text (default: the bundled one)")
    a = ap.parse_args(argv)
    with open(a.out, "w") as f:
        for i, line in enumerate(open(a.data)):
            s = score_turn(json.loads(line), a.background)
            f.write(json.dumps(s) + "\n")
            print(i + 1, s["id"], s["ncd_gain"], file=sys.stderr)


if __name__ == "__main__":
    main()
