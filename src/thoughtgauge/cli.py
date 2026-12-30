"""thoughtgauge <command> ...  (run `thoughtgauge <command> -h` for each)"""
import importlib
import sys

COMMANDS = {
    "share": ("share", "estimate how much of the wording in an AI session's replies your words predict (start here)"),
    "extract": ("transcripts", "agent logs (Claude Code, Codex) -> scoring set JSONL with controls"),
    "ratio": ("ratios", "typed input tiers vs output, per session"),
    "ngram": ("ngram", "character n-gram surprisal / PMI / KL per turn (needs numpy)"),
    "pmi": ("pmi", "language-model surprisal / PMI / KL per turn (torch or mlx-lm)"),
    "ncd": ("ncd", "normalised compression distance per turn"),
    "rmd": ("rmd", "EXPERIMENTAL: how much a model must be told to rebuild a paper, R_M(D) (run, report, validate, status, watch)"),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print("usage: thoughtgauge <command> [args]\n")
        print('A "words that came from you" meter for writing done with AI. It gives estimates, and it follows')
        print("wording: it does not measure ideas or thought.\n")
        for k, (_, h) in COMMANDS.items():
            print(f"  {k:8} {h}")
        if argv and argv[0] in ("--version", "-V"):
            from . import __version__
            print("\nthoughtgauge", __version__)
        return 0 if (not argv or argv[0] in ("-h", "--help", "--version", "-V")) else 2
    mod = importlib.import_module("thoughtgauge." + COMMANDS[argv[0]][0])
    return mod.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
