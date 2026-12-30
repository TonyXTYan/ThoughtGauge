"""The torch backend with a real (random, tiny) transformer, built here so that nothing is downloaded."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
EX = ROOT / "examples"

try:
    import torch
    import transformers
except ImportError:
    torch = None

from thoughtgauge import pmi, share  # noqa: E402


def tiny_model(folder):
    """A two-layer GPT-2 with random weights and a tokenizer that knows single characters."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    chars = ["<s>", "<unk>", "\n"] + [chr(i) for i in range(32, 127)]
    tok = Tokenizer(models.WordLevel({c: i for i, c in enumerate(chars)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", unk_token="<unk>").save_pretrained(folder)
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=len(chars), n_positions=4096, n_embd=32, n_layer=2, n_head=2, bos_token_id=0, eos_token_id=0)
    transformers.GPT2LMHeadModel(cfg).save_pretrained(folder)


@unittest.skipIf(torch is None, "needs the torch extra")
class TestTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["HF_HUB_OFFLINE"] = "1"
        cls.tmp = tempfile.TemporaryDirectory()
        tiny_model(cls.tmp.name)
        cls.lm = pmi.TorchLM(cls.tmp.name, "float32")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_chunked_scores_match_one_pass(self):
        """run_turn feeds the text in pieces with a cache; the same numbers must come from the whole text at once."""
        pre, target = "User: fit a damped cosine\n\nAssistant:", " the damping rate is 0.0213 per second" * 4
        (s,), _, n = pmi.run_turn(self.lm, [pre], target, 1000, kl=False)
        self.assertGreater(n, pmi.CHUNK)
        ids = [pmi.start_id(self.lm.hf)] + pmi.encode(self.lm, pre) + pmi.encode(self.lm, target)
        with torch.no_grad():
            lp = torch.log_softmax(self.lm.m(torch.tensor([ids], device=self.lm.dev)).logits[0].float(), -1)
        k = len(ids) - n
        whole = -sum(float(lp[i - 1, ids[i]]) for i in range(k, len(ids))) / pmi.LN2
        self.assertAlmostEqual(s, whole, delta=1e-3 * whole)

    def test_same_prompt_gives_no_credit(self):
        S, KL, _ = pmi.run_turn(self.lm, ["User: a\n\nAssistant:"] * 2, " a reply", 512)
        self.assertAlmostEqual(S[0], S[1], places=3)
        self.assertAlmostEqual(KL[1], 0, places=5)

    def test_pmi_command(self):
        out = Path(self.tmp.name) / "pmi.jsonl"
        args = ["--model", self.tmp.name, "--data", str(EX / "sample_scoring_set.jsonl"), "--out", str(out), "--max-ctx", "900"]
        with contextlib.redirect_stderr(io.StringIO()):
            pmi.main(args + ["--limit", "2"])
            pmi.main(args)   # resumes
        meta, *rows = [json.loads(ln) for ln in out.read_text().splitlines()]
        self.assertEqual(meta["meta"]["backend"], "torch")
        self.assertEqual(len({r["id"] for r in rows}), 5)
        for r in rows:
            self.assertAlmostEqual(r["pmi_net"], r["S_cq"] - r["S_cp"], places=6)

    def test_share_command_with_a_model(self):
        with contextlib.redirect_stdout(io.StringIO()) as o, contextlib.redirect_stderr(io.StringIO()):
            share.main([str(EX / "logs"), "--model", self.tmp.name, "--backend", "torch"])
        self.assertIn("that your words predict", o.getvalue())
        self.assertNotIn("compares spelling", o.getvalue())


if __name__ == "__main__":
    unittest.main()
