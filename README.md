# ThoughtGauge

How much must a language model be told before it can rebuild a paper?

ThoughtGauge measures that as a curve, R_M(D), with the experimental `rmd` command. A second command, `share`, reads
your chat logs and estimates how much of the AI's wording your prompts predict. Neither measures ideas.

The [project page](https://tonyxtyan.github.io/ThoughtGauge/) shows both, with pictures.

## How much a model must be told to rebuild a paper

Give a model a short brief of a paper and ask it to write the whole paper. Then check which of the paper's 50 key points
are missing: that share is the loss. A longer brief loses less. The measure is how long the brief has to be.

![Eight panels, one per model: the share of key points lost falls as the brief gets longer](docs/rmd_curves.svg)

**Reading a curve.** Take the orange line in the second panel: one paper, the author's first as lead, rebuilt by Flint
40B. The longer the brief, the less gets lost. Read it backwards for R_M(D): go across from a loss D to the line, then down
to the words. Here losing half takes a brief of about 200 words, losing a quarter 400 and losing a tenth 820.

No level is special: the curve is the measure. The order of the papers changes along it too: 54 of the 190 pairs of papers
swap places between D = 0.7 and 0.2.

**Before you read anything into it:**

- **It doesn't count what the authors contributed.** On 15 model-written texts whose briefs were known, of about 20 to 500
  words, the length it asks for barely moved with the length really used. Whichever level you take from D = 0.2 to 0.7, the
  log-log slope is between -0.03 and 0.10, where 1 would mean it tracks the input. At 0.4 it is 0.06 (95% interval -0.01 to
  0.13). It isn't a score of quality either.
- **Claude wrote the briefs and graded the rebuilds.** No local model passed the check as a judge.
- **Compare brief lengths only within one panel.** The length belongs to the model as much as to the paper: a model that
  knows more, or has seen the paper, needs telling less.

**What the figure took.** The rebuilds ran one at a time in LM Studio on an M4 Max Mac: 480 for each model, about 94 hours
for all eight. The hours are beside each name, for example 10.8 hours for Flint 40B. They come from the time stamps of the
finished rebuilds, with the long pauses between runs left out. They don't include Claude's part, which ran in the cloud and
wasn't timed: 20 lists of key points, 140 briefs, and 640 grading calls of six rebuilds each.

Each line is one published arXiv paper: the mean of three rebuilds per length, which are the dots. "The author" is the
author of ThoughtGauge. Orange bars are 95% intervals from the scatter between rebuilds, cut off at 0%; they leave out
the choice of brief and the grading. One paper starts at 100 words, because its shorter briefs were wrong.

Dots near 100% from 100 words up are kept, and they widen the error bars. Twenty of them are replies that were not a
paper: 18 from QwQ 32B and one from R1 Distill Qwen 14B were empty or a short note, and one from Qwen4 35B was an empty
web page. One more, from R1 Distill Qwen 14B, was a full paper that matched no key point.

### What R_M(D) means

In rate-distortion theory, R(D) is the least you must send for a receiver to rebuild a message with at most a loss D. Here
the message is a paper, what you send is a brief, and the receiver is a language model M that already knows some physics.

1. **Key points.** List 50 things that the paper says, each with a weight w of 1 to 3, and freeze the list.
2. **Briefs.** Write briefs of about 10, 20, 50, 100, 200, 500 and 1,000 words, and one that is only the title.
3. **Rebuild.** M writes the paper from one brief and what it already knows, three times per brief.
4. **Grade.** A judge who isn't told which brief was used gives each key point a score s of 0, 0.5 or 1. The loss is
   d(k) = 1 - sum(w s) / sum(w), averaged over the three rebuilds from k words.
5. **Read off.** R_M(D) = min {k : d(k) <= D}, interpolated in log k between two brief lengths. The tool
   prints it at D = 0.4, 0.2 and 0.1, which is only a habit. One known gap: when the title alone already gets under D and a
   longer brief does worse, it gives a later crossing or none ([issue 11](https://github.com/TonyXTYan/ThoughtGauge/issues/11)). At the levels it
   prints, that never happened in the curves here.

Rate-distortion theory takes the best of all possible briefs. This takes the ones that were written, so a better brief
could be shorter. A low R_M(D) says that the paper is easy for this model to fill in, which can mean familiar, short on
detail or well summarised. It doesn't say which.

## Run it

You need Python 3.10 or later, and git. The basic install brings in no other packages.

```
git clone https://github.com/TonyXTYan/ThoughtGauge
cd ThoughtGauge
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

### Rebuild a paper: `rmd`, experimental

```
# check that it works: random answers instead of a model, so the numbers mean nothing
thoughtgauge rmd run examples/sample_paper.md --out runs/try --decoder mock --judge mock

# a real paper: an arXiv number, or a .pdf, .tex, .md or .txt file
thoughtgauge rmd run 2612.03009 --out runs/first \
    --decoder lmstudio:YOUR_MODEL --author anthropic:CLAUDE_MODEL --judge anthropic:CLAUDE_MODEL
```

It gives a model three jobs:

- **The decoder** rebuilds the paper. This is the model you are measuring. `lmstudio:` is LM Studio's server on your
  machine, started with 32k of context, and `openai:MODEL@URL` is any server with an OpenAI-style API, such as Ollama.
- **The author** writes the key points and the briefs. Unless you name one, the decoder does it.
- **The judge** grades, and it decides whether the curve means anything. The default, Qwen3 14B, marks almost everything as
  present, so don't trust a curve made with it. `anthropic:` needs an API key in `ANTHROPIC_API_KEY`, costs money and
  sends the paper there.

One paper takes 56 model calls: the key points, 7 briefs, 24 rebuilds and 24 grades. A judge on the Anthropic API grades
six at a time, which makes 36. On an M4 Max Mac the 24 rebuilds of one paper took from
about 18 minutes (Nemotron 3 Nano 30B) to an hour and a half (QwQ 32B), before any grading. Every answer is saved, so a
stopped run picks up where it was. PDFs also need `pip install ".[pdf]"`, and the plot `".[plot]"`.

**Use a new `--out` whenever you change the paper, a model or a setting.** The tool doesn't notice the change and would
reuse the old answers ([issue 12](https://github.com/TonyXTYan/ThoughtGauge/issues/12)).

To use a local judge, check it first: let it grade a run that a judge you trust has graded.

```
thoughtgauge rmd validate runs/first/papers/arxiv_2612.03009 --judge lmstudio:YOUR_JUDGE
```

The mark set for the judges here was a kappa of 0.8. In December 2026 Qwen3.8 27B, Qwen4 35B and Gemma 4 31B all fell
short: [the figures](MEASURES.md#the-measures).

### Score your chat logs: `share`

It works on your machine and calls no API.

```
thoughtgauge share examples/logs       # two made-up sessions
thoughtgauge share                     # your newest Claude Code or Codex session
thoughtgauge share path/to/log.jsonl   # one session, or a folder of them
```

The first of those prints this. The range is wide because the sessions are tiny and the default gauge compares spelling:

```
session    turns  typed words       low     high
b0000000       3           48      8.3%      76%
a0000000       3           89      9.0%     100%

Estimated share of the wording in the replies that your words predict: 9.2% to 94%.
  An estimate by one gauge, not a guarantee: it can credit you for text the model would have written anyway.
  It follows wording and does not measure ideas: see the failed rewording test in the README.
  You typed 137 words in 6 turns; the output is 1,770 characters.
  Gauge: ngram, best reading 10%.
  This gauge compares spelling, so it can miss your point when the model puts it in other words.
  A local language model usually reads higher and narrows the range, but follows wording too: --model NAME
```

- `--files` also counts text that the agent wrote to files.
- `--json` prints one line of numbers per session, so `thoughtgauge share --json >> my_share.jsonl` keeps a
  record. Keep one: the estimate needs your prompts, and the finished text alone does not give them back.
- A log holds your prompts. Keep logs and score files out of public repositories.

A local language model usually reads higher than the default gauge and narrows the range, but it follows wording too. It
needs an extra, and the first `torch` run downloads the model:

```
pip install ".[torch]"
thoughtgauge share examples/logs --model Qwen/Qwen3-0.6B-Base --backend torch

pip install ".[mlx]"                   # Apple silicon, with a model LM Studio has already downloaded
thoughtgauge share examples/logs --model qwen38-27b
```

### What has been run (Dec 2026)

- **The curves:** eight local models rebuilt the papers in LM Studio on a Mac, with the same frozen prompts as `rmd`.
  Claude's briefs and grades came in as job files (the `queue` backend).
- **On Linux:** the install, `rmd` with random answers, the three `share` commands and the test suite. On macOS: the
  test suite only.
- **Not run:** anything on Windows, `rmd` against the real Anthropic API, and `share` with a real language model, on any
  system. Its `--model` path has only been tried with tiny models with random weights, on the `torch` backend. That
  shows that the code runs and nothing about its accuracy.

## What the chat log number means

For each reply, `share` asks how much easier its wording is to predict once you have seen the prompt. Here is one made-up
reply of 154 words. It never changes. Only the prompt that it's scored against does:

| prompt | words | typed / produced | best reading | range |
|---|---|---|---|---|
| "Write the methods paragraph for our cavity ringdown. We switch the laser off with an AOM ..." | 57 | 37% | 19% | 18% to 92% |
| the same request in new words | 61 | 40% | 7.2% | 6.0% to 100% |
| 58 words about a week of dinners | 58 | 38% | 0.1% | 0% to 90% |

**It isn't words in over words out.** The three prompts are about equally long, so that ratio hardly moves. The reading
does, because it counts only what your words tell the gauge about the reply's words. The fall from 19% to 7.2% is also the
gauge's weakness: both prompts ask for the same thing, and it noticed only the wording. The first two rows are in
`examples/one_reply`.

**How it's worked out.** Take a frozen language model q, the scorer. A text x costs S(x) = -log2 q(x) bits: the more
surprising, the costlier. Let p be your prompt and r the reply, all given the conversation so far. The numbers on the
right are for the first prompt.

| step | | example |
|---|---|---|
| **Credit.** A prompt that helps to predict the reply makes it cheaper. | S(r) - S(r given p) | 3,845 - 2,894 = 951 bits |
| **Control.** Almost any prompt saves a little, so score the reply after made-up prompts p~ of the same length too. The lower credit counts. | S(r given p~) - S(r given p) | 3,582 - 2,894 = 688 bits |
| **Low end.** Take off 1.645 standard deviations of the made-up prompts' luck, and divide by the bits of the reply. | (credit - luck) / S(r given p~) | 18% (19% before the luck) |
| **High end.** By the chain rule a prompt can't earn more bits than it holds. Pretend every bit was new and used, and multiply by a fitted factor f, which is 2 for the default gauge. | f S(p) / S(r given p~) | 2 x 1,656 / 3,582 = 92% |

**Neither end is a bound.** Both come from one scorer, and even the prompt about dinners has a high end of 90%:
[why, and what was checked](MEASURES.md#what-the-range-means).

### What it can't tell you

- **Whose ideas they are.** The score follows wording. That was tested, and [it failed](#the-rewording-test-failed).
- **What your words caused.** The model might have written the same thing without you. The test suite has a case
  with zero true influence and a low end of 29%, and nothing in the log gives it away. To show cause, you would
  rerun the conversation without your words, on the model that wrote it.
- **What you gave without typing it.** Files, images and pasted text earn nothing, and choosing between two
  answers counts as the few bits of the word you typed.
- **Whether you were right.** A wrong instruction can score as well as a right one. The first prompt with a wrong decay
  time still reads 18%, against 19%.

## The rewording test, failed

**Question.** Does the score follow what you said, or how you worded it? Take a real prompt and make two
changed copies: one says the same thing in new words, the other keeps the words but changes one fact. Score
the same, unchanged reply against each. A turn counts as recognised when the rewording moves net PMI less
than the changed fact does. Net PMI is the kind of credit that `pmi` reports and `share` adds up.

**Pass mark, fixed before scoring.** Qwen3.8 27B recognises at least 65% of the turns, and the lower end of
its 95% interval is above 50%.

| scorer | main test, 290 turns (30 Dec 2026) | first look, 60 turns (23 Dec 2026) |
|---|---|---|
| Qwen3.8 27B | **31%** (26 to 37), failed | 75% (63 to 84) |
| Qwen3 32B | 33% (28 to 38) | not run |
| SmolLM2 1.7B | 30% (25 to 36) | 47% (35 to 59) |
| Qwen3 0.6B base | 25% (21 to 30) | 52% (39 to 64) |
| character model (`ngram`) | not run | 23% (14 to 35) |

Brackets are 95% Wilson intervals. The main test was run to check the 75%, and it did not hold up, so please
don't quote the 75% without the 31%. A bigger model did not help either: the 27B and the 32B model
don't differ (exact McNemar p = 0.69).

What this test can't tell you:

- **Why the result dropped.** Claude wrote the changed prompts for the first 60 turns and Gemma 4 31B for the
  290. The turns were different too. No run separates the two.
- **That reworded prompts earn nothing.** They earn most of the credit. Over the 290 turns the 27B model kept
  82% of its total net PMI after rewording and 90% after a changed fact (worked out after the result was
  known). The comparison is also uneven: a typical rewording changed 83% of the words, a typical fact change
  one word.
- **Whether every rewrite was good.** Automatic checks dropped 10 of 300 prompts. The planned reading of 30
  pairs by a person was waived before the result was seen, and they were only looked over afterwards, so
  that look was not blind.
- **What happens when the model rewords your idea.** Only prompts were changed, never replies.
- **Other people.** All the prompts came from one person's sessions with AI agents. They are private, so this
  repository holds the counts and not the data.

## Why it is still called ThoughtGauge

The question behind it is how much of the *thought* in a text is yours: the input that the model could not have supplied
on its own. Nothing here measures that. `rmd` measures what a model has to be told, and `share` measures wording. Both are
poor stand-ins.

## More

- [MEASURES.md](MEASURES.md): the other four measures (`ratio`, `ncd`, `ngram`, `pmi`) and `rmd`, how to run
  them, how each one fails, what was checked, and which numbers will expire.
- [`docs/`](docs/) is the project page and the figure above. `python tools/make_site.py` refreshes its numbers, and a push
  to `main` that changes it publishes it.

## Contributing

Issues and pull requests are welcome: new transcript readers (other agents and chat
exports), new measures, judge validations for other models. Please never commit real
transcripts; add made-up examples like those in `examples/`.

`pip install -e ".[dev]" && pytest -q tests`

## Licence

MIT, see `LICENSE`.
