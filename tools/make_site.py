"""Write the gauge's numbers on the site (docs/index.html) from the made-up examples.

    python tools/make_site.py            # rewrite them in docs/index.html
    python tools/make_site.py --check    # fail if the page no longer matches what the code gives

The page is one static file with no build step: publish docs/ as it is. The R_M(D) panels in it are a finished
figure, drawn from grades that are not in this repository, so this script leaves them alone.
"""
import argparse
import contextlib
import glob
import html
import io
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from thoughtgauge import share  # noqa: E402
from thoughtgauge.ngram import K  # noqa: E402
from thoughtgauge.transcripts import read_any  # noqa: E402

PAGE = os.path.join(ROOT, "docs", "index.html")
BLOCK = re.compile(r'(<script type="application/json" id="data">)(.*?)(</script>)', re.S)


def surprisal(prompt, reply):
    """Bits of each character of the reply after this prompt, by the default character gauge."""
    m = share.NgramGauge._Model()
    head, typed, tail = "User:", " " + prompt.strip(), "\n\nAssistant:"
    m.read(head)
    m.read(typed, head)
    hist, out = m.read(tail, (head + typed)[-K:]), []
    for x in reply:
        out.append(-math.log2(m.prob(hist, x)))
        m.update(hist, x)
        hist = (hist + x)[-K:]
    return out


def one_reply():
    """One made-up reply against four prompts: the numbers `share` prints, and where the bits were saved."""
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "examples", "one_reply", "*.jsonl"))):
        ((name, ((turn,), chars)),) = share.session_turns(read_any([f], files=False)).items()
        bits = share.NgramGauge()(turn)
        c = share.combine([turn], [bits], chars)
        r = share.share(c, share.NgramGauge.stretch)
        reply = " " + turn["reply"].strip()
        own, none = surprisal(turn["human"], reply), surprisal("", reply)
        assert abs(sum(own) - bits["own"]) < 1e-6 and abs(sum(none) - bits["none"]) < 1e-6
        words = [round(sum(none[i] - own[i] for i in range(*m.span())), 1) for m in re.finditer(r"\s*\S+", reply)]
        out[name] = dict(prompt=turn["human"], low=share.pct(r["low"]), high=share.pct(r["high"]),
                         reading=share.pct(r["reading"]), none=round(bits["none"]), own=round(bits["own"]),
                         control=round(sum(bits["ctrl"]) / len(bits["ctrl"])), typed=round(bits["typed"]), words=words)
    return dict(reply=turn["reply"], prompts=out)


# ---------------------------------------------------------------- pieces of the page
NAMES = {"original": "As typed", "reworded": "Same request, new words", "one-fact": "One fact changed", "short": "Eight words"}
FOUND = {
    "original": "The credit falls on words that were typed. The last two sentences, which the prompt never asked for, earn almost nothing.",
    "reworded": "The request is the same and only the words are new. The low end falls from {original} to {reworded}.",
    "one-fact": "The prompt now says 9.6 microseconds, and the reply still says 14.2. The low end barely moves: {original} to {one-fact}.",
    "short": "Eight words can’t predict much, so the range stops at {short_high}.",
}
# the rewording test: turns recognised, turns scored (counts from the README's table; the prompts are private)
TEST = [("Qwen3.8 27B", (90, 290), (45, 60)), ("Qwen3 32B", (95, 290), None), ("SmolLM2 1.7B", (88, 290), (28, 60)),
        ("Qwen3 0.6B base", (73, 290), (31, 60)), ("Character model", None, (14, 60))]
PASS = 65


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * p, 100 * (c + h)


def step(b):
    return "b4" if b > 35 else "b3" if b > 20 else "b2" if b > 10 else "b1" if b > 3 else ""


def printed(folder):
    with contextlib.redirect_stdout(io.StringIO()) as o:
        share.main([os.path.join(ROOT, "examples", folder)])
    return o.getvalue().rstrip()


def pieces():
    """{name: HTML}, one for each <!--name-->...<!--/name--> in the page, and the data its script reads."""
    one, e, out = one_reply(), html.escape, {}
    P = one["prompts"]
    ends = {k: v["low"] for k, v in P.items()} | {"short_high": P["short"]["high"]}
    first = P["original"]
    out["picks"] = "".join(
        f'<label class="pick"><input type="radio" name="prompt" value="{k}"{" checked" if k == "original" else ""}>'
        f'<b>{NAMES[k]}</b><span class="val">{v["low"]} to {v["high"]}</span><span class="track">'
        f'<i style="left:{v["low"]};right:{100 - float(v["high"][:-1]):g}%"></i><u style="left:{v["reading"]}"></u></span></label>\n'
        for k, v in P.items())
    out["said"] = f"<q>{e(first['prompt'])}</q>"
    out["reply"] = " ".join(f'<span class="{step(b)}">{e(w)}</span>' for w, b in zip(one["reply"].split(), first["words"]))
    out["found"] = FOUND["original"]
    out["out"] = e(printed("logs"))
    n = {k: f"{v:,}" for k, v in first.items() if isinstance(v, int)}
    out["eg1"] = f"For the first prompt above, the default gauge gives {n['none']} − {n['own']} = {first['none'] - first['own']:,} bits."
    out["eg2"] = f"{n['control']} − {n['own']} = {first['control'] - first['own']:,} bits. That is lower, so it is the credit."
    out["eg3"] = (f"Best reading: {first['control'] - first['own']:,} of {n['control']} bits, or {first['reading']}. "
                  f"With the luck taken off: {first['low']}.")
    out["eg4"] = f"2 × {n['typed']} of {n['control']} bits, or {first['high']}."

    def lane(r, cls, top):
        lo, p, hi = wilson(*r)
        return (f'<span class="{cls}"><i style="left:{lo:.1f}%;width:{hi - lo:.1f}%;top:{top + 3}px"></i><b style="left:{p:.1f}%;top:{top + 5}px"></b>'
                f'<em style="left:{hi + 1.5:.1f}%;top:{top - 5}px">{p:.0f}%</em></span>')

    out["test"] = "".join(
        f'<div class="row"><span>{m}</span><div class="lane"><span class="pass" style="left:{PASS}%"></span>'
        + (lane(big, "new", 14) if big else "") + (lane(small, "old", 38) if small else "") + "</div></div>\n"
        for m, big, small in TEST) + (
        '<div class="row"><span class="nohead"></span><div class="axis"><span style="left:0;transform:none">0%</span><span style="left:25%">25%</span>'
        f'<span style="left:{PASS}%">pass mark {PASS}%</span><span style="left:100%;transform:translateX(-100%)">100%</span></div></div>')

    data = dict(one={k: dict(prompt=v["prompt"], words=v["words"], found=FOUND[k].format(**ends)) for k, v in P.items()})
    return out, json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def build(page):
    out, data = pieces()
    for k, v in out.items():
        page, n = re.subn(f"(<!--{k}-->).*?(<!--/{k}-->)", lambda m: m[1] + v + m[2], page, flags=re.S)
        assert n == 1, k
    return BLOCK.sub(lambda m: m[1] + data + m[3], page)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    with open(PAGE, encoding="utf-8") as f:
        page = f.read()
    new = build(page)
    if a.check:
        return 0 if new == page else sys.exit("docs/index.html is out of date: run python tools/make_site.py")
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
