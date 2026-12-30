# Measures

What each command computes, how to run it, how it fails and what was checked. Start with the
[README](README.md): it covers `rmd` and `share`.

## All measures

None of these measures ideas. When several agree, the number depends less on the scorer, but it is still
a number about wording.

| command | estimates | needs | fails when |
|---|---|---|---|
| `ratio` | typed input (raw, loose, strict tiers) against output tokens, also as compressed "prose-equivalent" tokens | stdlib | one sentence carrying the key idea counts the same as "make it blue" |
| `ncd` | normalised compression distance: is the reply closer to your words than to another session's? | stdlib | short prompts against long replies all sit near 1 |
| `ngram` | character n-gram surprisal of the reply with and without your prompt: PMI, KL | numpy | sees spelling and shared words, not meaning |
| `pmi` | the same with a real language model: surprisal, PMI, net PMI against a wrong-prompt control, KL | torch or mlx-lm, a small local model | the same idea comes in new words ([test](README.md#the-rewording-test-failed)); the level moves several-fold between model sizes, rankings much less |
| `rmd` (experimental) | how much model M must be told to rebuild the text, R_M(D); not the author's contribution | stdlib + an LLM (local or API) | the text was written from very different amounts of input (it barely notices); the judge is weak, as the default one is; the model has memorised the text |

The first four, and `share`, work on agent transcripts (Claude Code, Codex): one row per user turn.
`rmd` works on finished documents: papers, drafts, talk scripts.

## Extras

`pip install ".[ngram,plot,pdf]"` from a clone, or
`pip install "thoughtgauge[ngram,plot,pdf] @ git+https://github.com/TonyXTYan/ThoughtGauge"`.
They are `ngram` (numpy), `torch` (torch + transformers), `mlx` (mlx-lm, Apple silicon), `plot` (matplotlib) and
`pdf` (pypdf).

## Quick start on your own sessions

```
# 1. transcripts -> scoring set (one turn per line, with a wrong-prompt control from another session)
thoughtgauge extract ~/.claude/projects/<project>/ --out turns.jsonl

# 2. ratios per session
thoughtgauge ratio ~/.claude/projects/<project>/ --out ratios.json

# 3. per-turn information measures
thoughtgauge ncd   --data turns.jsonl --out ncd.jsonl
thoughtgauge ngram --data turns.jsonl --out ngram.jsonl
thoughtgauge pmi   --backend torch --model Qwen/Qwen3-0.6B-Base --data turns.jsonl --out pmi_q06.jsonl
```

`extract` replaces things that look like keys, tokens, passwords, private IP addresses and
email addresses with `[REDACTED ...]`, but it cannot know what else in your sessions is
private. **Keep `turns.jsonl` and every score file out of public repositories**; a separate private
repository works well.

Try it first on the made-up sessions in `examples/logs/`; their replies are short, so add
`--min-reply 100` to `extract`. The outputs are in `examples/`.

### Small local models (LM Studio)

Everything runs on a laptop.

- `pmi --backend mlx` loads models already downloaded by LM Studio (`~/.lmstudio/models`,
  or `--store`), offline. `--model` is an alias from `pmi.MLX_MODELS` or a folder name.
  Run two or more sizes (for example a 0.6B base model and a 4B-8B model) for error bars.
- `rmd` talks to LM Studio's server: Developer > start server, load a decoder and a judge
  with 32k context, then

```
thoughtgauge rmd run 2612.03009 mypaper.pdf draft.tex --out runs/local \
    --decoder lmstudio:qwen3-8b --judge lmstudio:qwen3-14b --workers 1
thoughtgauge rmd report --out runs/local
```

Use model names as `curl localhost:1234/v1/models` lists them. Other backends:
`openai:MODEL@URL` (Ollama, vLLM, llama.cpp), `anthropic:MODEL`, `queue` (an agent answers
job files), `mock` (plumbing tests). Every model answer is cached, so a killed run resumes.

## The measures

**Ratios.** Input tiers per user turn: *raw* (everything), *loose* (pasted code, logs, quotes
and URLs removed; commands and bare acknowledgements count zero), *strict* (loose turns
that add at least four new content words or correct the model). Output tiers: *visible*
replies and, for Claude Code, the *final* text that survives in files (replayed Write/Edit
calls). Both sides are also given in prose-equivalent tokens: lzma bits after a fixed
background text divided by the bits per token of ordinary prose, which discounts
repetition and boilerplate.

**Surprisal and PMI** (`ngram`, `pmi`). With context c, your prompt p, reply r and a prompt
p~ from another session, a frozen model q gives S(r|c,p), S(r|c), S(r|c,p~) and
S(p|c). PMI = S(r|c) - S(r|c,p) is how many bits of the reply your prompt explains;
net PMI = S(r|c,p~) - S(r|c,p) is what your words explain beyond any user turn;
KL summed over the reply estimates the same quantity with less variance.
"Transfer" = PMI / S(p|c) is bits of reply explained per bit you supplied.

### What the range means

Write S(.) for surprisal in bits under the scorer q. For a consistent model

S(r|c) - S(r|c,p) = S(p|c) - S(p|c,r) <= S(p|c),

so the credit q gives a prompt never exceeds the bits q says you typed. That is a statement about
the scorer, not about what your words caused.

- **Low end:** the credited bits, summed over the session and divided by the bits of all its
  output. It is the lower of two readings, against no prompt and against made-up prompts of the
  same length, less 1.645 standard deviations of the luck of those made-up prompts.
- **High end:** the bits you typed over the bits of the output, as if every one were new and
  used, times a fitted factor: 2.0 for the character gauge, 1.5 for a language model. A stronger
  scorer predicts the model's prose better than it predicts you, so it puts this end higher.

**Neither end is a bound.** Let P be the model that really wrote the reply. On average

E[S(r) - S(r|p)] = I_P(r;p) + D(P(r) || q(r)) - E_p D(P(r|p) || q(r|p)).

The first term is what your words really carried. The last makes the scorer read low, as when an
idea is reworded past recognition. The middle one makes it read high: if q expects a reply only after
your prompt, but the model would have written it anyway, you get credit for nothing. The test suite has
such a case, with zero true influence and a low end of 29%. Both errors vanish when the scorer is
the model that wrote the reply.

What was checked (Dec 2026, character gauge). These compare the range with known briefs and with
other scorers. None of them measures what the words caused:

| check | result |
|---|---|
| 20 model-written papers, each from one known brief of 6 to 500 words | the brief's share by word count was inside the range for all 20 |
| the same papers: best reading over that word share, median | 0.32 (6-9 words), 1.05 (about 20), 0.81 (about 100), 0.61 (about 500) |
| 22 real sessions: the reading of a 27B model | inside the range for all 22; the factor 2.0 was chosen on these sessions, and without it 18 were inside |
| the same sessions with another session's prompts swapped in | the low end stayed at 0 for 21 of 22; the other gave 0.2% |

What it does not cover:

- **Ideas.** The score follows wording: see [the rewording test](README.md#the-rewording-test-failed).
- **Cause.** Showing that needs the same conversation rerun without your words on the model that wrote
  it. A log can't do that.
- **Other scorers.** "Share" is relative to q. A scorer stronger than the 27B model may read above
  the high end. For a language-model gauge the factor 1.5 was checked with 0.6B and 1.7B models
  against the 27B one, and there was nothing stronger to check the 27B against.
- **Long conversations with a known answer.** The known briefs are single prompts; no multi-turn session
  with a known share exists yet, only the comparison between gauges.
- **What you did not type.** Files, images and pasted text earn nothing, and choosing between two
  answers counts as the few bits of the word you typed.
  Comments you leave on a page and voice transcripts do count as your words.
- **Quality.** It counts information, so a detailed wrong instruction scores as well as a right one.

**NCD.** (C(xy) - min(C(x), C(y))) / max(C(x), C(y)) with lzma after the background;
`ncd_gain` = NCD to the control prompt minus NCD to yours. If the maximum individual
conditional compression cost is zero or negative (possible because encoded sizes are quantised),
the distance is undefined and written as JSON `null`. The batch continues; `ncd_gain` is `null`
if either required distance is undefined.

**R_M(D), experimental.** This is how much model M must be told to rebuild a text. It is not the
author's contribution. In 15 model-written texts with known briefs of about 20 to 500 words,
rebuilt by 7 local decoders, R_M(0.4) barely moved with the length of the brief: the log-log slope is
0.06 (95% interval -0.01 to 0.13), where 1 would mean it tracks the input. At other levels it is as flat: 0.08, 0.10,
0.07, 0.06, 0.03 and -0.03 for D = 0.7, 0.6, 0.5, 0.4, 0.3 and 0.2 (9 of the 105 rebuilt texts never reached 0.3, and 24
never reached 0.2; they are left out). Within one decoder it
still ranks papers by how much has to be said.

The default judge, Qwen3 14B, agreed poorly with a frontier model's grades: kappa 0.12 to 0.24
depending on the settings, against 0.90 when the frontier model re-graded its own. It marks almost
everything as present, so don't rely on a curve made with the defaults.
Three larger local judges also fell short of the mark of 0.8 set for them in Dec 2026: kappa 0.78 and 0.79 for
Qwen3.8 27B on two papers, 0.71 and 0.68 for Qwen4 35B, 0.74 and 0.64 for Gemma 4 31B. So no local judge has passed.

How it works. For one document: build a frozen 50-item rubric; write briefs of k = 0 (title
only), 10, 20, 50, 100, 200, 500 and 1000 words; have model M rebuild the document from each
brief three times; have a blind judge grade each rebuild against the rubric;
d = 1 - weighted rubric recall. R_M(D) is the brief length at which d falls to D,
interpolated in log-words, reported at D = 0.4, 0.2 and 0.1, also in bits.
It is also the most expensive measure here. The prompts are written for physics
papers and frozen (their hash is stored with every run).

Validate a small judge before trusting a local curve: `thoughtgauge rmd validate` re-grades
already-graded rebuilds (any `papers/<slug>` folder from an earlier run, for example one
judged by a frontier model) and reports agreement, Cohen's kappa and the d(k) curve under each
judge. In the reference run, a frontier judge re-grading with this prompt reached kappa 0.90
and r = 0.997 on per-paper d(k) curves; judge for yourself how close a local judge must come.

## Example: R_M(D) for eleven arXiv papers

Experimental: read these as how much this one model had to be told, not as what the authors contributed.

`examples/rmd_arxiv_reference/` holds the results of a reference run (Dec 2026, a frontier model
as author, decoder and judge through the `queue` backend): rubrics, per-paper curves and
`rmd_bench_curves.png`. The paper texts and rebuilds are not included, because the papers'
licences do not all allow redistribution; rerun with the arXiv ids to reproduce.

| paper | words | R(0.4) | R(0.2) | R(0.1) | d at k=0 |
|---|---|---|---|---|---|
| 2411.08356 (2024), Bell test proposal with helium atoms | 4806 | 75 | 249 | 370 | 0.57 |
| 2502.12392 (2025), Bell correlations of metastable helium | 3117 | 16 | 140 | 273 | 0.55 |
| 2507.21211, nanoparticle Schrödinger cats | 4881 | 80 | 273 | 495 | 0.98 |
| 2601.16892, position verification with loophole-free Bell | 5298 | 81 | 174 | 358 | 0.85 |
| 2606.08870, Th-229 nuclear clock | 3457 | 134 | 304 | 449 | 0.87 |
| 2607.05193, first exosatellite | 6094 | 114 | 296 | 458 | 0.96 |
| 2607.20366, X(2370) glueball | 2985 | 112 | 250 | 365 | 0.89 |
| 2611.36053, Bell test over 10.2 km free space | 2249 | 105 | 250 | 370 | 0.75 |
| 2612.03009, squeezed light from collective emission | 5153 | 29 | 187 | 338 | 0.95 |
| 2612.07575, QSDC with squeezed light | 5281 | 80 | 216 | 374 | 0.94 |
| 2612.08212, interaction-protected entanglement | 5481 | 44 | 166 | 314 | 1.00 |

R in words of brief. A paper of 2,000-6,000 words needed a brief of 270-500 words (about 6-17% of
its length) for the rebuild to recover 90% of the rubric.

**Open-weight models.** The README shows [the curves of eight open-weight decoders on 20 arXiv
papers](README.md#how-much-a-model-must-be-told-to-rebuild-a-paper), with briefs and grades by Claude.

**Memorisation.** The two papers published before the model's training cutoff start at
d ≈ 0.56 from the title alone; everything newer starts at 0.75-1.00. For such papers R_M(D)
is shorter because the model remembers the paper. Compare drafts
and papers newer than the model.

## Lasting vs expiring

- Lasting: before you say that a gauge follows ideas, reword the input and change one fact in it, and see
  which moves the score more; compare your input with the output on several measures at once; use a
  wrong-prompt control; log your input as you go, because the finished text
  alone does not give it back; blind rubric grading; validate the judge before trusting a curve.
- Expiring (Dec 2026): the stretch factors in `share.STRETCH`, fitted against one 27B model; the
  character model as the default gauge (`share.DEFAULT_MODEL`); the model names and LM Studio folder names in `pmi.MLX_MODELS` and
  the defaults; the judge ratings; the rewording scores, which belong to four scorers; the prose calibration
  constant (10.89 bits per token; recompute with `text.calibrate`).

## Caveats

- Rule-based tiers and regexes are tuned on English chat with coding agents.
- d in R_M(D) is rubric recall only: extra wrong claims in a rebuild are counted separately
  (`wrong`), not in d.
- `ncd` is a clean re-implementation; the first audit's NCD script was not kept.
- The compression background (`src/thoughtgauge/data/background_gpl3.txt`) is the GPL-3
  licence text, used only as fixed data so short texts compress sensibly. Its licence
  allows verbatim copies; it does not apply to this package's code.
