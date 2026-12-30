# ThoughtGauge

How much of the wording in an AI's replies could be predicted from what you typed?

ThoughtGauge reads the log of a Claude Code or Codex session and answers with a range. It measures wording,
not ideas, and the range is an estimate, not a bound. It runs on your machine and calls no API.

The [project page](https://tonyxtyan.github.io/ThoughtGauge/) shows one reply scored against four prompts.

## Run it

You need Python 3.10 or later, and git. The basic install brings in no other packages.

```
git clone https://github.com/TonyXTYan/ThoughtGauge
cd ThoughtGauge
python3 -m venv .venv
source .venv/bin/activate
pip install .

thoughtgauge share examples/logs       # two made-up sessions
thoughtgauge share                     # your newest Claude Code or Codex session
thoughtgauge share path/to/log.jsonl   # one session, or a folder of them
```

The first `share` prints:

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

The range is this wide because the sessions are tiny and the default gauge compares spelling.

- `--files` also counts text that the agent wrote to files.
- `--json` prints one line of numbers per session, so `thoughtgauge share --json >> my_share.jsonl` keeps a
  record. Keep one: the estimate needs your prompts, and the finished text alone does not give them back.
- A log holds your prompts. Keep logs and score files out of public repositories.

**With a language model as the gauge.** A local model usually reads higher and narrows the range, but it
follows wording too. It needs an extra, and the first `torch` run downloads the model:

```
pip install ".[torch]"
thoughtgauge share examples/logs --model Qwen/Qwen3-0.6B-Base --backend torch

pip install ".[mlx]"                   # Apple silicon, with a model LM Studio has already downloaded
thoughtgauge share examples/logs --model qwen38-27b
```

**What has been run (Dec 2026).** On Linux: the install, the three `share` commands and the test suite. On macOS:
the test suite only. Not run: anything on Windows, and `share` with a real language model, on any system. Its
`--model` path has only been tried with tiny models with random weights, on the `torch` backend. That shows that
the code runs and nothing about its accuracy.

## What the number means

Take a frozen language model q, the scorer. A text x costs S(x) = -log2 q(x) bits: the more surprising, the
costlier. Let p be your prompt and r the reply, all given the conversation so far. The numbers on the right
are for the first prompt in the [sample below](#one-reply-four-prompts).

| step | | example |
|---|---|---|
| **Credit.** A prompt that helps to predict the reply makes it cheaper. | S(r) - S(r given p) | 3,845 - 2,894 = 951 bits |
| **Control.** Almost any prompt saves a little, so score the reply after made-up prompts p~ of the same length too. The lower credit counts. | S(r given p~) - S(r given p) | 3,582 - 2,894 = 688 bits |
| **Low end.** Take off 1.645 standard deviations of the made-up prompts' luck, and divide by the bits of the reply. | (credit - luck) / S(r given p~) | 18% (19% before the luck) |
| **High end.** By the chain rule a prompt can't earn more bits than it holds. Pretend every bit was new and used, and multiply by a fitted factor f, which is 2 for the default gauge. | f S(p) / S(r given p~) | 2 x 1,656 / 3,582 = 92% |

So 18% to 92% reads: according to this scorer, the prompt predicts somewhere between about a fifth and nearly
all of the wording. **Neither end is a bound**: [why, and what was checked](MEASURES.md#what-the-range-means).

## What it can't tell you

- **Whose ideas they are.** The score follows wording. That was tested, and [it failed](#the-rewording-test-failed).
- **What your words caused.** The model might have written the same thing without you. The test suite has a case
  with zero true influence and a low end of 29%, and nothing in the log gives it away. To show cause, you would
  rerun the conversation without your words, on the model that wrote it.
- **What you gave without typing it.** Files, images and pasted text earn nothing, and choosing between two
  answers counts as the few bits of the word you typed.
- **Whether you were right.** A detailed wrong instruction scores as well as a right one.

**Why it is still called ThoughtGauge.** The question behind it is how much of the *thought* in a text
is yours: the input that the model could not have supplied on its own. Nothing here measures that. Wording is
what it can measure, and wording is a poor stand-in.

## Sample results

### One reply, four prompts

One made-up reply about a cavity ringdown (860 characters), scored with the default gauge against four made-up
prompts. Run it with `thoughtgauge share examples/one_reply`:

| prompt | words | low | high |
|---|---|---|---|
| as typed | 57 | 18% | 92% |
| the same request in new words | 61 | 6.0% | 100% |
| as typed, but with a wrong decay time | 57 | 17% | 93% |
| "Write the methods paragraph for our cavity ringdown." | 8 | 1.1% | 20% |

New words cost two thirds of the low end, and a wrong fact costs almost nothing. This is one example, made to
show the mechanism; the [rewording test](#the-rewording-test-failed) is the evidence.

### How much a model must be told to rebuild a paper

Experimental, like the `rmd` command that makes it, and neither a score of a paper's quality nor a measure of
what its authors contributed. A model rebuilds a paper from a brief of a given length, and a judge counts how
many of 50 key points came back.

![Eight panels, one per model: the share of key points recovered rises with the length of the brief](docs/rmd_curves.svg)

Each line is one published arXiv paper: the mean of three rebuilds per length, which are the dots. "The
author" is the author of ThoughtGauge. Claude wrote the briefs and graded the rebuilds, because no local model
passed the check as a judge. Orange bars are 95% intervals from the scatter between rebuilds, cut off at 100%;
they leave out the choice of brief and the grading. One paper starts at 100 words, because its shorter briefs
were wrong.

Dots near zero from 100 words up are kept, and they widen the error bars. Twenty of them are replies that were
not a paper: 18 from QwQ 32B and one from R1 Distill Qwen 14B were empty or a short note, and one from Qwen4
35B was an empty web page. One more, from R1 Distill Qwen 14B, was a full paper that matched no key point.

[MEASURES.md](MEASURES.md#the-measures) says what such a curve does and doesn't show.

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

## More

- [MEASURES.md](MEASURES.md): the other four measures (`ratio`, `ncd`, `ngram`, `pmi`) and `rmd`, how to run
  them, how each one fails, what was checked, and which numbers will expire.
- [`docs/`](docs/) is the project page, one static file. `python tools/make_site.py` refreshes its numbers, and a push
  to `main` that changes it publishes it.

## Contributing

Issues and pull requests are welcome: new transcript readers (other agents and chat
exports), new measures, judge validations for other models. Please never commit real
transcripts; add made-up examples like those in `examples/`.

`pip install -e ".[dev]" && pytest -q tests`

## Licence

MIT, see `LICENSE`.
