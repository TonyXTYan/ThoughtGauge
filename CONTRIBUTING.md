# Contributing

Thanks for helping. A few ground rules:

- **No real transcripts, ever.** Not in code, tests, examples, issues or history. Use made-up
  sessions like those in `examples/logs/`. If you commit one by mistake, say so in an issue;
  removing it needs a history rewrite, not a new commit.
- One canonical module per measure in `src/thoughtgauge/`. Change a measure in place and note it
  in the docstring, rather than adding a second version beside it.
- The R_M(D) prompts in `rmd.py` are frozen; their hash goes into every run. A change to them is
  a new version of the measure: `PROMPTS_SHA` changes by itself, so say why in the pull request.
- Model names and defaults expire. Mark them with a month (for example "Dec 2026").
- Run `pytest -q tests` before opening a pull request. Tests must run without model downloads, network
  or secrets (use the `mock` backend, fake LMs, or the tiny random model in `tests/test_language_model.py`).
