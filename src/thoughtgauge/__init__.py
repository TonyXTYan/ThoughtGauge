"""ThoughtGauge: estimates of how much of an AI-assisted text came from the person.

"Thought" here means the input from the person that the model could not have supplied
on its own. No method in this package measures thought directly; each one estimates
that input a different way:

  ratios  token counts of what you typed (in tiers) against what came out
  ngram   character n-gram surprisal and pointwise mutual information (no downloads)
  pmi     language-model surprisal, PMI and KL with a local open-weight model
  ncd     normalised compression distance between your prompt and the reply
  rmd     (experimental) R_M(D): how much model M must be told to rebuild a text to distortion D

See README.md for what each number means and where it fails.
"""
__version__ = "0.1.0"
