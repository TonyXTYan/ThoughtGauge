#!/usr/bin/env python3
"""Language-model surprisal, PMI and KL per turn, with a local open-weight model.

Per turn (earlier conversation c, your prompt p, reply r, a prompt p~ from another session),
a frozen causal LM q gives, in bits:
  S_cp  = S(r | c, p)    = -log2 q(r | c, p)      reply surprisal with your prompt
  S_c   = S(r | c)       = -log2 q(r | c, '')     prompt removed
  S_cq  = S(r | c, p~)                            wrong-prompt control
  S_p   = S(p | c)                                your prompt's own information to this scorer
  KL_c  = sum_i KL( q(.|c,p,r<i) || q(.|c,r<i) )  how far your prompt moves the predictive distribution
  KL_q  = the same against the control prompt
and derived
  pmi      = S_c - S_cp      pointwise conditional mutual information i(r ; p | c)
  pmi_net  = S_cq - S_cp     what *your* words explain beyond any user turn
  share    = pmi / S_c,  net_share = pmi_net / S_cq
  transfer = pmi / S_p       bits of reply explained per bit you supplied
  bits_per_prompt_token = pmi_net / prompt tokens
E_{r~q(.|c,p)}[pmi] = E[KL_c], so KL_c is a lower-variance estimate of the same quantity.
All of these follow wording. They do not measure ideas: see "The rewording test, failed" in README.md.

Backends
  --backend mlx   (Apple silicon) loads weights already on disk with mlx-lm, offline
                  (HF_HUB_OFFLINE=1). --model is an alias below, a folder under --store
                  (default ~/.lmstudio/models, where LM Studio keeps its downloads) or a path.
  --backend torch (any machine) --model is a Hugging Face id or a local folder.
Text goes through in chunks with a key-value cache; only per-token numbers are kept.
The meta line records model, dtype, backend, context limit, script hash and input
content hash. Resume only a matching run; older outputs without the input hash or
any incompatible settings need a new output file. --limit may change to continue
a partial run. A matching model identifier is not a hash of its weights.
Run two or more models:
the level of the numbers moves several-fold between model sizes; the ranking of turns
moves much less.
"""
import argparse, json, math, hashlib, os, sys

LN2 = math.log(2)
CHUNK = 64
STORE = os.path.expanduser(os.environ.get("THOUGHTGAUGE_MODEL_STORE", "~/.lmstudio/models/"))
MLX_MODELS = {  # alias -> folder under STORE; LM Studio folder names, Dec 2026 (expiring)
    "qwen3-06b-base": "mlx-community/Qwen3-0.6B-Base-bf16",
    "qwen3-06b": "lmstudio-community/Qwen3-0.6B-MLX-4bit",
    "qwen3-17b": "lmstudio-community/Qwen3-1.7B-MLX-bf16",
    "qwen35-08b": "mlx-community/Qwen3.5-0.8B-MLX-8bit",
    "smollm2-17b": "HuggingFaceTB/SmolLM2-1.7B-Instruct-Q8-mlx",
    "gemma3-270m": "lmstudio-community/gemma-3-270m-it-MLX-4bit",
    "gemma3-1b": "mlx-community/gemma-3-1b-it-4bit",
    "gemma4-e2b": "lmstudio-community/gemma-4-E2B-it-MLX-4bit",
    "qwen38-27b": "lmstudio-community/Qwen3.8-27B-MLX-4bit",
}


from .text import fmt


def start_id(hf):
    if hf.bos_token_id is not None:
        return hf.bos_token_id
    d = hf.convert_tokens_to_ids("<|endoftext|>")
    return d if isinstance(d, int) and d != hf.unk_token_id else hf.eos_token_id


class TorchLM:
    def __init__(self, name, dtype):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.t = torch
        self.dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.hf = AutoTokenizer.from_pretrained(name)
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(self.dev).eval()

    def new(self):
        return {"past": None}

    def step(self, state, ids):
        """feed ids, return log-softmax rows (float32, natural log) for each fed position"""
        t = self.t
        x = t.tensor([ids], device=self.dev)
        with t.no_grad():
            try:   # transformers renames past_key_values to cache from 5.40
                o = self.m(input_ids=x, cache=state["past"], use_cache=True)
            except TypeError:
                o = self.m(input_ids=x, past_key_values=state["past"], use_cache=True)
        state["past"] = getattr(o, "cache", None) or o.past_key_values
        return t.log_softmax(o.logits[0].float(), -1)

    def pick(self, lp, nxt):
        return (-lp[self.t.arange(len(nxt)), self.t.tensor(nxt, device=lp.device)] / LN2).tolist()

    def kl(self, a, b):  # sum over rows of KL(a||b) in bits
        return float(((a.exp() * (a - b)).sum(-1) / LN2).sum())

    def last(self, lp):
        return lp[-1:]

    def cat(self, a, b):
        return self.t.cat([a, b], 0)


class MlxLM:
    def __init__(self, mid, dtype, store=None):
        os.environ["HF_HUB_OFFLINE"] = "1"
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.mx, self.mk = mx, make_prompt_cache
        mx.set_cache_limit(int(0.5e9))
        folder = MLX_MODELS.get(mid, mid)
        path = folder if os.path.isdir(folder) else os.path.join(store or STORE, folder)
        if not os.path.isdir(path):
            sys.exit(f"not found: {path}")
        self.m, tok = load(path)
        self.hf = getattr(tok, "_tokenizer", tok)

    def new(self):
        return {"cache": self.mk(self.m)}

    def step(self, state, ids):
        mx = self.mx
        lg = self.m(mx.array([ids]), cache=state["cache"])
        lg = getattr(lg, "logits", lg)[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        mx.eval(lp)
        return lp

    def pick(self, lp, nxt):
        mx = self.mx
        g = mx.take_along_axis(lp, mx.array(nxt)[:, None], axis=-1)[:, 0]
        return [-v / LN2 for v in g.tolist()]

    def kl(self, a, b):
        mx = self.mx
        v = (mx.exp(a) * (a - b)).sum(axis=-1).sum()
        mx.eval(v)
        r = float(v.item()) / LN2
        mx.clear_cache()
        return r

    def last(self, lp):
        return lp[-1:]

    def cat(self, a, b):
        return self.mx.concatenate([a, b], axis=0)


def encode(lm, text):
    return lm.hf(text, add_special_tokens=False)["input_ids"]


def run_turn(lm, prefixes, target, max_ctx, kl=True):
    """prefixes: list of strings. Returns per-prefix target surprisal (bits), KL of prefix 0 against each other, n tokens.
    The target is tokenized once, on its own, so every condition scores the same token sequence."""
    t = encode(lm, target)[: max_ctx // 2]
    room = max_ctx - len(t) - 1
    states, prev = [], []
    for pre in prefixes:
        p = [start_id(lm.hf)] + encode(lm, pre)[-room:]
        st = lm.new()
        lp = None
        for a in range(0, len(p), CHUNK * 8):
            lp = lm.step(st, p[a:a + CHUNK * 8])
        states.append(st)
        prev.append(lm.last(lp))
    S = [0.0] * len(prefixes)
    KL = [0.0] * len(prefixes)
    for a in range(0, len(t), CHUNK):
        x = t[a:a + CHUNK]
        rows = []
        for k, st in enumerate(states):
            lp = lm.step(st, x)
            full = lm.cat(prev[k], lp[:-1])        # predictive distributions for the tokens in x
            S[k] += sum(lm.pick(full, x))
            prev[k] = lm.last(lp)
            rows.append(full)
        for k in range(1, len(states)) if kl else ():
            KL[k] += lm.kl(rows[0], rows[k])
    return S, KL, len(t)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="thoughtgauge pmi", description="LM surprisal/PMI/KL per turn.")
    ap.add_argument("--backend", choices=["mlx", "torch"], default="torch")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--store", help="model folder root for --backend mlx (default ~/.lmstudio/models)")
    a = ap.parse_args(argv)
    with open(a.data, "rb") as source:
        input_bytes = source.read()
    with open(__file__, "rb") as source:
        script_hash = hashlib.sha256(source.read()).hexdigest()[:16]
    meta = {"model": a.model, "backend": a.backend, "dtype": a.dtype, "max_ctx": a.max_ctx,
            "script_sha256": script_hash, "input_sha256": hashlib.sha256(input_bytes).hexdigest()}
    if a.backend == "mlx":
        store = os.path.abspath(os.path.expanduser(a.store or STORE))
        meta["store_sha256"] = hashlib.sha256(os.fsencode(store)).hexdigest()
    all_rows = [json.loads(line) for line in input_bytes.splitlines()]
    input_ids = {r["id"] for r in all_rows}
    rows = all_rows[:a.limit] if a.limit else all_rows

    # Verify provenance before loading the model or opening the output for append.
    done = set()
    has_meta = False
    separator = False
    if os.path.exists(a.out):
        with open(a.out) as existing:
            for index, line in enumerate(existing):
                try:
                    d = json.loads(line)
                except ValueError:
                    ap.error("output contains invalid JSON; use a new --out file")
                if index == 0:
                    if not isinstance(d, dict) or d.get("meta") != meta:
                        ap.error("output metadata does not match this run (model, settings, script or input); "
                                 "use a new --out file")
                    has_meta = True
                else:
                    if not isinstance(d, dict) or "id" not in d or "meta" in d:
                        ap.error("output contains an invalid score row; use a new --out file")
                    if d["id"] not in input_ids or d["id"] in done:
                        ap.error("output contains an unknown or duplicate score id; use a new --out file")
                    done.add(d["id"])
                separator = not line.endswith("\n")
    lm = MlxLM(a.model, a.dtype, a.store) if a.backend == "mlx" else TorchLM(a.model, a.dtype)
    with open(a.out, "a") as f:
        if not has_meta:
            f.write(json.dumps({"meta": meta}) + "\n")
        elif separator and any(r["id"] not in done for r in rows):
            f.write("\n")
        for k, r in enumerate(rows):
            if r["id"] in done:
                continue
            reply = " " + r["reply"].strip()
            (s_cp, s_c, s_cq), (_, kl_c, kl_q), n = run_turn(
                lm, [fmt(r["context"], r["human"]), fmt(r["context"], ""), fmt(r["context"], r["shuffled_human"])],
                reply, a.max_ctx)
            head = (r["context"].strip() + "\n\nUser:") if r["context"].strip() else "User:"
            (s_p,), _, nh = run_turn(lm, [head], " " + r["human"].strip(), a.max_ctx)
            pmi, pmi_net = s_c - s_cp, s_cq - s_cp
            out = {"id": r["id"], "surface": r.get("surface"), "reply_tokens": n, "prompt_tokens": nh,
                   "S_cp": s_cp, "S_c": s_c, "S_cq": s_cq, "S_p": s_p, "KL_c": kl_c, "KL_q": kl_q,
                   "pmi": pmi, "pmi_net": pmi_net,
                   "share": pmi / s_c if s_c > 0 else None, "net_share": pmi_net / s_cq if s_cq > 0 else None,
                   "transfer": pmi / s_p if s_p > 0 else None,
                   "bits_per_prompt_token": pmi_net / nh if nh else None}
            f.write(json.dumps(out) + "\n")
            f.flush()
            print(f"{k+1}/{len(rows)} {r['surface']:12} share={out['share']:.3f} net={out['net_share']:.3f} KL={kl_c:.1f}",
                  file=sys.stderr)


if __name__ == "__main__":
    main()
