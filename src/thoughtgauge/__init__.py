"""ThoughtGauge: a "words that came from you" meter for writing done with AI.

It estimates how much of the wording in a model's replies can be predicted from the words
you typed. That is not proof that your words caused it, and it does not measure ideas or
thought (the input that the model could not have supplied on its own): with a 27B scorer,
rewording a prompt moved the score less than changing one fact in only 31% of 290 turns,
against a pass mark of 65%. See "The rewording test, failed" in README.md.

  ratios  token counts of what you typed (in tiers) against what came out
  ngram   character n-gram surprisal and pointwise mutual information (no downloads)
  pmi     language-model surprisal, PMI and KL with a local open-weight model
  ncd     normalised compression distance between your prompt and the reply
  rmd     (experimental) R_M(D): how much model M must be told to rebuild a text to distortion D

See README.md for what each number means and where it fails.
"""
__version__ = "0.1.0"
