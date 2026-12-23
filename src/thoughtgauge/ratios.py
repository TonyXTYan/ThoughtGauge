"""Token ratios: what you typed, in tiers, against what came out.

Input tiers (per user turn, deterministic rules):
  raw        everything in the user turn
  loose      after removing pasted material: code blocks, quoted lines (>), log and
             traceback lines, symbol-heavy lines, URLs; commands and bare acknowledgements
             ('ok', 'go ahead', 'commit and push') count zero
  strict     loose turns that add at least 4 new content words not yet seen in the
             conversation, or that correct the model ('should', 'wrong', 'instead', ...)
Output tiers:
  visible    the assistant's visible replies
  final      text that survives in files at the end (replayed Write/Edit calls) plus the
             last reply; Claude Code logs only
Both sides are also given as prose-equivalent tokens: lzma bits after a fixed background,
divided by the bits per token of ordinary prose (see text.prose_tokens). That discounts
repetition and boilerplate on either side.

The ratio output/input is a crude upper bound on leverage, not a measure of thought: one
typed sentence that carries the key idea counts the same as one that says 'make it blue'.
"""
import collections
import glob
import json
import os
import re
import sys

from .text import est_tokens, prose_tokens

ACK = re.compile(r"^(?:(?:ok(?:ay)?|yes|yeah|yep|sure|go|go ahead|carry on|continue|keep going|proceed|do it|sounds good|"
                 r"great|thanks?|thank you|commit|push|commit and push|merge|run it|next|resume|status|lgtm|y|k|hmm|"
                 r"accept them all)[\s.!?,]*)+$", re.I)
CMD = re.compile(r"^\s*(/\w+|\[Request interrupted by user\]|Pressed the button)", re.I)
LOGLINE = re.compile(r"(Traceback|^\s*File \"|Error:|Exception|^\s*at \S+\(|\d\d:\d\d:\d\d|^\s*[\[{].*[\]}]\s*$|^\s*\$ |^\s*>>>)")
URL = re.compile(r"https?://\S+")
STOP = set("""the a an and or but if then so to of in on at for with from by is are was were be been it its this that these those i you
we he she they me my your our us do does did can could would should will shall may might not no yes as into about over under than too
very just also some any all each more most other such only own same there here what which who whom when where why how let make made
get got have has had please""".split())
CORR = re.compile(r"\b(should|are you sure|double check|correct|right\?|doesn.t look|no|not|don'?t|doesn'?t|isn'?t|wrong|instead|"
                  r"actually|rather|shouldn'?t|but|bug|broken|missing|fix)\b", re.I)


def split_pasted(text):
    """(typed, pasted): what the person wrote, and the code blocks, quotes, logs and URLs around it."""
    fence = re.compile(r"```.*?```", re.S)
    pasted = fence.findall(text)
    keep = []
    for ln in fence.sub(" ", text).splitlines():
        if ln.lstrip().startswith(">") or LOGLINE.search(ln) or (
                len(ln) > 40 and sum(not (c.isalnum() or c.isspace()) for c in ln) / len(ln) > 0.3):
            pasted.append(ln)
            continue
        pasted += URL.findall(ln)
        keep.append(URL.sub(" ", ln))
    return "\n".join(keep).strip(), "\n".join(pasted).strip()


def strip_pasted(text):
    return split_pasted(text)[0]


def content_words(t):
    return [w for w in re.findall(r"[a-zA-Z][a-zA-Z'\-]+", t.lower()) if w not in STOP and len(w) >= 4]


def classify(human, seen):
    """(class, loose_chars, strict_chars) for one user turn; `seen` = content words already in the conversation."""
    if not human.strip() or CMD.match(human):
        return "command", 0, 0
    c = strip_pasted(human)
    if ACK.match(c.strip()) or not c.split():
        return "ack", 0, 0
    new = [w for w in content_words(c) if w not in seen]
    if len(set(new)) >= 4 or (CORR.search(c) and len(c.split()) >= 3):
        return "strict", len(c), len(c)
    return "loose_only", len(c), 0


def session_ratios(rows, final_files=None):
    """rows: one session's rows (transcripts.read_*). Returns input tiers, output tiers and ratios."""
    seen, cls = set(), collections.Counter()
    raw = loose = strict = 0
    kept = []
    vis = []
    for r in sorted((r for r in rows if "_mark" not in r), key=lambda r: r["ts"]):
        if r["role"] == "assistant":
            vis.append(r["text"])
            seen |= set(content_words(r["text"]))
            continue
        if r["kind"] == "pasted":
            raw += len(r["text"])
            cls["pasted"] += 1
            continue
        c, l, s = classify(r["text"], seen)
        cls[c] += 1
        raw += len(r["text"])
        loose += l
        strict += s
        if l:
            kept.append(strip_pasted(r["text"]))
        seen |= set(content_words(r["text"]))
    visible = "\n\n".join(vis)
    out = dict(turns=dict(cls),
               input=dict(raw_tok=round(raw / 4), loose_tok=round(loose / 4), strict_tok=round(strict / 4),
                          loose_prose_tok=prose_tokens("\n".join(kept))),
               output=dict(visible_tok=round(est_tokens(visible)), visible_prose_tok=prose_tokens(visible)))
    if final_files is not None:
        final = "\n".join(final_files.values()) + ("\n" + vis[-1] if vis else "")
        out["output"].update(final_tok=round(est_tokens(final)), final_prose_tok=prose_tokens(final), files=len(final_files))
    i, o = out["input"], out["output"]
    out["ratio"] = {f"{ok}/{ik}": round(o[ok] / i[ik], 2) if i[ik] else None
                    for ok in ("visible_tok", "final_tok") if ok in o for ik in ("raw_tok", "loose_tok", "strict_tok")}
    lp = i["loose_prose_tok"][1]
    for ok in ("visible_prose_tok", "final_prose_tok"):
        if ok in o:
            out["ratio"][f"{ok}/loose_prose_tok"] = round(o[ok][1] / lp, 2) if lp else None
    return out


def main(argv=None):
    import argparse
    from .transcripts import read_any, replay_writes
    ap = argparse.ArgumentParser(prog="thoughtgauge ratio", description="Input/output token ratios per session.")
    ap.add_argument("logs", nargs="+", help="session .jsonl files or folders")
    ap.add_argument("--out", help="write JSON here (default: print)")
    a = ap.parse_args(argv)
    paths = []
    for p in a.logs:
        paths += sorted(glob.glob(os.path.join(p, "**", "*.jsonl"), recursive=True)) if os.path.isdir(p) else [p]
    res = {}
    for p in paths:
        rows = read_any([p])
        by = collections.defaultdict(list)
        for r in rows:
            by[r["session_id"]].append(r)
        for sid, rs in by.items():
            if any(r.get("role") == "user" for r in rs):
                res[sid] = session_ratios(rs, replay_writes([p]) if "/.codex/" not in p else None)
    js = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(js)
    else:
        print(js)
    for sid, r in res.items():
        print(sid[:12], "input loose", r["input"]["loose_tok"], "strict", r["input"]["strict_tok"],
              "visible", r["output"]["visible_tok"], "ratios", r["ratio"], file=sys.stderr)


if __name__ == "__main__":
    main()
