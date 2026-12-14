"""Shared text helpers: prompt formatting, token estimates and compression in bits."""
import lzma
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BACKGROUND_PATH = os.path.join(HERE, "data", "background_gpl3.txt")

# Bits per token of plain English prose under lzma after the bundled background text.
# Measured on about 3,400 words of ordinary English prose (Dec 2026). Used to turn compressed bits
# into "prose-equivalent tokens"; recalibrate with calibrate() for your own prose.
BITS_PER_PROSE_TOKEN = 10.89
CHUNK_CHARS = 17000


def fmt(context, prompt):
    """The text a scorer conditions on: earlier conversation, then the user's turn."""
    head = (context.strip() + "\n\n") if context.strip() else ""
    return f"{head}User: {prompt.strip()}\n\nAssistant:"


def est_tokens(text):
    """Rough BPE token count: four characters per token."""
    return len(text) / 4


def words(text):
    return len(text.split())


def lzma_bits(data):
    if isinstance(data, str):
        data = data.encode()
    return len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)) * 8


_BG = {}


def background(path=None):
    """(text, bits) of the background text that every conditional count starts from."""
    path = path or BACKGROUND_PATH
    if path not in _BG:
        with open(path) as f:
            t = f.read()
        _BG[path] = (t, lzma_bits(t))
    return _BG[path]


def cond_bits(text, bg_path=None):
    """Bits of text under lzma after the background: C(bg + text) - C(bg).

    The background soaks up lzma's fixed start-up cost, so short texts get sensible counts."""
    bg, lb = background(bg_path)
    return lzma_bits(bg + "\n" + text) - lb


def prose_tokens(text, bits_per_token=BITS_PER_PROSE_TOKEN, chunk=CHUNK_CHARS, bg_path=None):
    """(whole, chunked) prose-equivalent tokens: compressed bits divided by bits per prose token.

    'chunked' compresses in pieces of `chunk` characters, so repetition across a long
    text (pasted logs, boilerplate) is not discounted beyond one chunk."""
    if not text:
        return (0, 0)
    whole = cond_bits(text, bg_path) / bits_per_token
    ch = sum(cond_bits(text[i:i + chunk], bg_path) for i in range(0, len(text), chunk)) / bits_per_token
    return (round(whole), round(ch))


def calibrate(prose, bg_path=None):
    """Bits per estimated token for a sample of ordinary prose (sets the prose-token scale)."""
    return cond_bits(prose, bg_path) / est_tokens(prose)
