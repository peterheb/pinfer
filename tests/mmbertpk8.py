#!/usr/bin/env python3
"""mmBERT through pktito's int8 layout, emulated in numpy: is a weight
scale a row enough, or does pktito need one per 32 inputs?

    tests/mmbertpk8.py check --data DIR --checkpoint CKPT --pinfer-nll NLLDIR
    tests/mmbertpk8.py nll   --data DIR --checkpoint CKPT --out OUT BUILD ...
    tests/mmbertpk8.py tagger --checkpoint FT --actmax FT.npz --speakernames REPO \\
        --chunks REPO/data/cache/tier_a/hansard.jsonl
    tests/mmbertpk8.py logits --checkpoint FT --actmax FT.npz pk8/q8r/eq0.4/dense=pk8 \\
        TEXT | --jsonl IN.jsonl

pinfer's q8_0 has a weight scale (fp16) for every 32 inputs of a row.
pktito's PK_Q8 (~/libpktito-main/backend/kernels.h) has one f32 scale a
row, and its products are

    activations, per block of 32:  d = amax / 127, q = rint(x * (127 / amax))
    acc = 0; for each block b in order:
        s   = sum of w * q over the block            (an exact int32)
        acc = fmaf((float)s, d_b, acc)
    out = acc * ws[row]

with the row scale from its converter (tools/pktito_tools/pkf.py,
quantize_q8): s = max|w| / 127 in float64, q = rint(w / s), s stored as
f32. Its embedding would be PK_Q8R, the same rounding a row. This file runs
mmBERT's forward with every matrix product of the body in one of

  f32     x @ W^T in float32 (pinfer's f32 file, to fp32 rounding)
  q8_0    pinfer's: weights by tools/pinfer_tools/quant.py's quantize_q8_0,
          activations by backend/ref's pn_k_quantize_row_i8 (round half away),
          acc = fmaf(dw * dx, s, acc) a block at a time
  pk8     pktito's PK_Q8, as above

and the table as f32, q8_0 (per 32, fp16 scale) or q8r (PK_Q8R), and
everything else - LayerNorms, rope, attention with f32 K and V, GeGLU - in
float32 as pinfer does it. Equalization is the converter's own
(tools/pinfer_tools/convert.py, ModernbertFold) on the f32 weights.

Two places are emulated rather than reproduced. The integer block sums are
taken as float32 matrix products, which are exact here (every partial sum is
an integer under 127^2 * 32 < 2^24). fmaf is a float64 multiply-add rounded
to f32: the product of two floats is exact in float64, and the sum differs
from fmaf's single rounding only when a double rounding lands on a tie,
about once in 2^29 operations.

`check` holds the emulation to pinfer: f32 against transformers' states and
pinfer's f32 nll per token (tests/mmbertquant.py's dump), an equalized f32
build to the unequalized one bit for bit, and the q8_0 build paired against
pinfer's own equalized q8_0 per-token nll. `nll` is tests/mmbertquant.py's
measure (the same sequences, masks, head and cosine split, imported from
it) for builds named body/table[/eqALPHA], paired against f32/f32. `tagger`
runs a token-classification checkpoint (~/pktito-speakernames' layout:
head.dense, head.norm, token_heads.*) against transformers fp32 and counts
argmax flips and the largest logit difference, as that repo's
eval/quant_eval.py does, with head.dense in f32 or as the body. `logits`
prints `pinfer logits`' JSON for a build (ids, pieces, heads with labels),
for one text or one a line of a jsonl, so a per-row file can be a candidate
in the tagger's own paired gate before any of it is C. Its f32/q8_0 build
is within 0.005 of the logits of that layout's pinfer file (f32 body, q8_0
table, fp16 K/V where the emulation keeps fp32). Needs torch
and transformers. Keeps to 4 threads.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # its pool is otherwise one per core

import argparse, json, math, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.dont_write_bytecode = True
import mmbertquant as mq                                          # noqa: E402
from pinfer_tools import pnf, quant                               # noqa: E402
from pinfer_tools.convert import EQUALIZE_ALPHA, ModernbertFold   # noqa: E402

F32 = np.float32


def erf(x):
    import torch
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    return torch.special.erf(torch.from_numpy(x)).numpy()


def fmaf(a, b, c):
    """fmaf over float32 arrays (see the docstring for how close)."""
    return (a.astype(np.float64) * b + c).astype(F32)


# ------------------------------------------------------------ the weights --

def q8_0_rows(w):
    """A matrix through the converter's q8_0: int8 values [rows][nb][32]
    and the fp16 scales [rows][nb] as f32."""
    rows, cols = w.shape
    nb = cols // pnf.QK
    raw = quant.quantize_q8_0(w)
    d = np.ascontiguousarray(raw[:, :2 * nb]).view(np.float16).astype(F32)
    off = pnf.q8_qoff(cols)
    q = np.ascontiguousarray(raw[:, off:off + cols]).view(np.int8).reshape(rows, nb, pnf.QK)
    return q, d


def pk_rows(w):
    """A matrix through pktito's quantize_q8: int8 [rows][cols] and one f32
    scale a row (float64 scale for the rounding, stored as f32)."""
    m = np.asarray(w, np.float64)
    s = np.abs(m).max(1) / 127
    q = np.clip(np.rint(m / np.where(s == 0, 1, s)[:, None]), -127, 127).astype(np.int8)
    return q, s.astype(F32)


def table_lookup(emb, kind):
    """The embedding the forward reads, dequantized to f32 as each engine does."""
    if kind == "f32":
        return emb
    if kind == "q8_0":
        q, d = q8_0_rows(emb)
        return (q.astype(F32) * d[:, :, None]).reshape(emb.shape)
    if kind == "q8r":
        q, s = pk_rows(emb)
        return q.astype(F32) * s[:, None]
    raise SystemExit("table %r: f32, q8_0 or q8r" % kind)


# ------------------------------------------------------- the activations --

def pinfer_act(x):
    """backend/ref's pn_k_quantize_row_i8: d = amax/127, q = round half away
    of x * (1/d); a block whose d is not a normal float is zeros."""
    T, n = x.shape
    xb = x.reshape(T, n // 32, 32)
    amax = np.abs(xb).max(-1)
    with np.errstate(all="ignore"):
        d = amax / F32(127)
        ok = (d >= np.finfo(F32).tiny) & (d <= np.finfo(F32).max)
        v = xb * (F32(1) / np.where(ok, d, F32(1)))[..., None]
        q = np.trunc(v + np.where(v >= 0, F32(0.5), F32(-0.5)))
    q = np.clip(q, -127, 127)
    q[~ok] = 0
    return q.astype(F32), np.where(ok, d, F32(0))


def pk_act(x):
    """pktito's pk_k_quantize, blocks of 32: d = amax/127, q = rint(x * (127
    / amax)); a block with a NaN or inf, or amax under 2^-121, is zeros."""
    T, n = x.shape
    xb = x.reshape(T, n // 32, 32)
    amax = np.abs(xb).max(-1)
    ok = np.isfinite(xb).all(-1) & (amax >= F32(2.0 ** -121))
    with np.errstate(all="ignore"):
        d = amax / F32(127)
        q = np.rint(xb * (F32(127) / np.where(ok, amax, F32(1)))[..., None])
    q[~ok] = 0
    return q, np.where(ok, d, F32(0))


# ---------------------------------------------------------- the products --

class Matrix:
    """y = x W^T for a [rows][cols] weight, in one of f32, q8_0 or pk8."""

    def __init__(self, w, kind):
        self.kind, self.rows = kind, w.shape[0]
        if kind == "f32":
            self.wt = np.ascontiguousarray(w.T)
        elif kind == "q8_0":
            q, self.d = q8_0_rows(w)
            self.qt = np.ascontiguousarray(q.astype(F32).transpose(1, 2, 0))  # [nb][32][rows]
        elif kind == "pk8":
            q, self.ws = pk_rows(w)
            nb = w.shape[1] // 32
            self.qt = np.ascontiguousarray(q.astype(F32).reshape(self.rows, nb, 32).transpose(1, 2, 0))
        else:
            raise SystemExit("body %r: f32, q8_0 or pk8" % kind)

    def __call__(self, x):
        if self.kind == "f32":
            return x @ self.wt
        qx, dx = (pinfer_act if self.kind == "q8_0" else pk_act)(x)
        s = np.matmul(qx.transpose(1, 0, 2), self.qt)             # [nb][T][rows], exact
        acc = np.zeros((x.shape[0], self.rows), F32)
        for b in range(s.shape[0]):
            if self.kind == "q8_0":
                acc = fmaf(self.d[None, :, b] * dx[:, b, None], s[b], acc)
            else:
                acc = fmaf(s[b], dx[:, b, None], acc)
        return acc if self.kind == "q8_0" else acc * self.ws


# ------------------------------------------------------------- the model --

class Source:
    """The checkpoint's tensors in the shape ModernbertFold reads."""

    def __init__(self, w):
        self.w = w

    def shape(self, name):
        return self.w[name].shape

    def rows(self, name, r0, r1, col0=0, col1=None, cols=None):
        return self.w[name][r0:r1, col0:col1]


def load_weights(ckpt):
    from safetensors.numpy import load_file
    w = load_file(os.path.join(ckpt, "model.safetensors"))
    return {k: v.astype(F32) for k, v in w.items()}, json.load(open(os.path.join(ckpt, "config.json")))


def equalize(w, cfg, stats, alpha):
    """The converter's fold applied to the f32 tensors: matrices through
    ModernbertFold.rows, norm vectors by its column vectors."""
    L, H, I = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]
    fold = ModernbertFold(Source(w), stats, L, H, I, alpha)
    out = dict(w)
    for name in set(fold.cols) | set(fold.rowmul):
        if w[name].ndim == 2:
            out[name] = np.asarray(fold.rows(name, 0, w[name].shape[0]), F32)
        else:
            out[name] = w[name] * fold.cols[name]
    return out


def layernorm(x, g, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + F32(eps)) * g


class Encoder:
    """mmBERT's body (arch/modernbert.c's block) with its products as `body`
    and its table as `table`. A tagger checkpoint's trunk and heads come
    along when it has them, head.dense as `head_dense` (default f32)."""

    def __init__(self, w, cfg, body="f32", table="f32", head_dense="f32", over=None):
        self.L, self.H = cfg["num_hidden_layers"], cfg["hidden_size"]
        self.nh = cfg["num_attention_heads"]
        self.hd = self.H // self.nh
        self.eps = cfg.get("norm_eps", 1e-5)
        self.radius = cfg.get("local_attention", 128) // 2
        every = cfg.get("global_attn_every_n_layers", 3)
        lt = cfg.get("layer_types")
        self.glob = ([t == "full_attention" for t in lt] if lt
                     else [l % every == 0 for l in range(self.L)])
        rp = cfg.get("rope_parameters") or {}
        self.theta = [((rp.get("full_attention") or {}).get("rope_theta") or cfg.get("global_rope_theta", 160000.0))
                      if g else
                      ((rp.get("sliding_attention") or {}).get("rope_theta") or cfg.get("local_rope_theta", 160000.0))
                      for g in self.glob]
        P = "model."
        self.emb = table_lookup(w[P + "embeddings.tok_embeddings.weight"], table)
        self.emb_norm = w[P + "embeddings.norm.weight"]
        self.final_norm = w[P + "final_norm.weight"]
        self.layers = []
        for l in range(self.L):
            p = P + "layers.%d." % l
            qkv = w[p + "attn.Wqkv.weight"]
            wi = w[p + "mlp.Wi.weight"]
            I = wi.shape[0] // 2
            kind = lambda role: (over or {}).get(role, body)
            self.layers.append(dict(
                attn_norm=w.get(p + "attn_norm.weight"),
                wq=Matrix(qkv[:self.H], kind("wq")), wk=Matrix(qkv[self.H:2 * self.H], kind("wk")),
                wv=Matrix(qkv[2 * self.H:], kind("wv")), wo=Matrix(w[p + "attn.Wo.weight"], kind("wo")),
                mlp_norm=w[p + "mlp_norm.weight"],
                gate=Matrix(wi[:I], kind("gate")), up=Matrix(wi[I:], kind("up")),
                down=Matrix(w[p + "mlp.Wo.weight"], kind("down"))))
        self.heads = None
        if "head.dense.weight" in w and any(k.startswith("token_heads.") for k in w):
            names = sorted({k.split(".")[1] for k in w if k.startswith("token_heads.")})
            self.dense = Matrix(w["head.dense.weight"], head_dense)
            self.head_norm = w["head.norm.weight"]
            self.heads = {n: (w["token_heads.%s.weight" % n], w.get("token_heads.%s.bias" % n))
                          for n in names}

    def rope(self, x, theta):
        T = x.shape[0]
        inv = 1.0 / (theta ** (np.arange(0, self.hd, 2, dtype=np.float64) / self.hd))
        f = np.outer(np.arange(T, dtype=np.float64), inv)
        cos = np.cos(np.concatenate([f, f], 1)).astype(F32)[:, None, :]
        sin = np.sin(np.concatenate([f, f], 1)).astype(F32)[:, None, :]
        h = self.hd // 2
        rot = np.concatenate([-x[..., h:], x[..., :h]], -1)
        return x * cos + rot * sin

    def states(self, ids):
        """Final-normed states [T][hidden], what `pinfer embed --dump` writes."""
        ids = np.asarray(ids)
        T = len(ids)
        x = layernorm(self.emb[ids], self.emb_norm, self.eps)
        pos = np.arange(T)
        near = np.abs(pos[:, None] - pos[None, :]) <= self.radius
        for l, Ly in enumerate(self.layers):
            h = x if Ly["attn_norm"] is None else layernorm(x, Ly["attn_norm"], self.eps)
            q = self.rope(Ly["wq"](h).reshape(T, self.nh, self.hd), self.theta[l])
            k = self.rope(Ly["wk"](h).reshape(T, self.nh, self.hd), self.theta[l])
            v = Ly["wv"](h).reshape(T, self.nh, self.hd)
            sc = np.matmul(q.transpose(1, 0, 2), k.transpose(1, 2, 0)) * F32(1 / math.sqrt(self.hd))
            if not self.glob[l]:
                sc = np.where(near[None], sc, F32(-np.inf))
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            sc /= sc.sum(-1, keepdims=True)
            att = np.matmul(sc, v.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(T, self.H)
            x = x + Ly["wo"](att)
            h = layernorm(x, Ly["mlp_norm"], self.eps)
            g = Ly["gate"](h)
            g = F32(0.5) * g * (F32(1) + erf(g * F32(1 / math.sqrt(2))))
            x = x + Ly["down"](g * Ly["up"](h))
        return layernorm(x, self.final_norm, self.eps)

    def logits(self, ids):
        """Per head [T][labels]: the trunk (dense, erf GELU, LayerNorm) and
        the linear heads, from the states."""
        z = self.dense(self.states(ids))
        z = F32(0.5) * z * (F32(1) + erf(z * F32(1 / math.sqrt(2))))
        z = layernorm(z, self.head_norm, self.eps)
        return {n: z @ W.T + (b if b is not None else 0) for n, (W, b) in self.heads.items()}


def build(w, cfg, spec, stats):
    """`body/table[/eq[ALPHA]][/dense=KIND][/KIND=ROLE,ROLE]`, e.g.
    pk8/q8r/eq0.6 (eq alone is the converter's default α), pk8/q8r/eq/
    q8_0=down (every layer's w_down as q8_0, the rest as pk8; roles wq wk wv
    wo gate up down)."""
    parts = spec.split("/")
    body, table = parts[0], parts[1] if len(parts) > 1 else parts[0]
    hd, over = "f32", {}
    for p in parts[2:]:
        if p.startswith("eq"):
            w = equalize(w, cfg, stats, float(p[2:]) if len(p) > 2 else EQUALIZE_ALPHA)
        elif p.startswith("dense="):
            hd = p[6:]
        elif "=" in p:
            k, roles = p.split("=", 1)
            over.update((r, k) for r in roles.split(","))
        else:
            raise SystemExit("build %r: what is %r?" % (spec, p))
    return Encoder(w, cfg, body, table, hd, over)


# ------------------------------------------------------------ the measures --

def corpus(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    seqs = mq.sequences(args.data, args.langs.split(","), tok)
    added = set(tok.get_added_vocab().values())
    ordinary = np.array([i for i in range(len(tok)) if i not in added])
    cor = [mq.masked(ids, k, len(tok), ordinary) for k, (_, ids) in enumerate(seqs)]
    initial = np.concatenate([mq.word_initial(tok, ids) for k, (_, ids) in enumerate(seqs) if k % 4 == 0])
    return tok, seqs, cor, initial


def run_nll(enc, head, seqs, cor, limit=None):
    nll, langs = [], []
    for k, ((lang, ids), (shown, pick)) in enumerate(zip(seqs, cor)):
        if limit is not None and k >= limit:
            break
        h = enc.states(shown)
        nll.append(head.nll(h[pick], np.asarray(ids)[pick]))
        langs += [lang] * len(pick)
    return np.concatenate(nll), np.array(langs)


def paired(d):
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 and d.std() > 0 else 0.0
    return d.mean(), se, (d.mean() / se if se else 0.0)


def cmd_check(args):
    w, cfg = load_weights(args.checkpoint)
    stats = dict(np.load(args.actmax))
    tok, seqs, cor, _ = corpus(args)
    head = mq.Head(args.checkpoint)
    n = args.limit
    print("%d of %d sequences" % (n, len(seqs)), flush=True)

    # f32 against transformers' states, clean text
    import torch
    from transformers import AutoModel
    torch.set_num_threads(4)
    ref = AutoModel.from_pretrained(args.checkpoint, attn_implementation="eager", dtype=torch.float32).eval()
    f32 = Encoder(w, cfg)
    worst, cmin = 0.0, 1.0
    for _, ids in seqs[:min(n, 8)]:
        with torch.no_grad():
            r = ref(input_ids=torch.tensor([ids])).last_hidden_state[0].numpy()
        o = f32.states(ids)
        worst = max(worst, float(np.abs(o - r).max() / np.abs(r).max()))
        cmin = min(cmin, float(((o * r).sum(1) / np.linalg.norm(o, axis=1) / np.linalg.norm(r, axis=1)).min()))
    print("f32 against transformers' states, %d sequences: max |d| / max |state| %.2e, min cos %.7f"
          % (min(n, 8), worst, cmin), flush=True)
    del ref

    # the equalized f32 build is the f32 build's bits
    eq = build(w, cfg, "f32/f32/eq", stats)
    same = all(np.array_equal(f32.states(ids), eq.states(ids)) for _, ids in seqs[:4])
    print("f32 equalized at a %.2g against f32, 4 sequences: %s" % (EQUALIZE_ALPHA, "the same bits" if same else "DIFFERENT"))
    del eq

    # per-token nll against pinfer's own dumps (tests/mmbertquant.py --out)
    def dump(name):
        return np.loadtxt(os.path.join(args.pinfer_nll, name + ".nll"))
    mine, _ = run_nll(f32, head, seqs, cor, n)
    theirs = dump(args.f32_name)[:len(mine)]
    print("f32 nll against pinfer's f32 file, %d tokens: max |d| %.2e, mean d %+.2e"
          % (len(mine), np.abs(mine - theirs).max(), (mine - theirs).mean()), flush=True)
    q = build(w, cfg, "q8_0/q8_0/eq", stats)
    mq8, _ = run_nll(q, head, seqs, cor, n)
    pq8 = dump(args.q8_name)[:len(mine)]
    for label, a, b in (("emulated q8_0 eq against emulated f32", mq8, mine),
                        ("pinfer's q8_0 eq against pinfer's f32", pq8, theirs),
                        ("emulated q8_0 eq against pinfer's q8_0 eq", mq8, pq8)):
        m, se, t = paired(a - b)
        print("  %-42s d %+.4f +- %.4f  t %+6.2f  (%d tokens; |d| > 0.01 at %d)"
              % (label, m, se, t, len(a), int((np.abs(a - b) > 0.01).sum())), flush=True)
    print("  correlation of the two q8_0 builds' per-token shifts from f32: %.3f"
          % np.corrcoef(mq8 - mine, pq8 - theirs)[0, 1])


def cmd_nll(args):
    w, cfg = load_weights(args.checkpoint)
    stats = dict(np.load(args.actmax))
    tok, seqs, cor, initial = corpus(args)
    head = mq.Head(args.checkpoint)
    os.makedirs(args.out, exist_ok=True)
    n_scored = sum(len(p) for _, p in cor)
    print("%d sequences in %d languages, %d scored; %d clean positions, %d word-initial content"
          % (len(seqs), len(set(l for l, _ in seqs)), n_scored,
             sum(len(i) for k, (_, i) in enumerate(seqs) if k % 4 == 0), int(initial.sum())), flush=True)
    ref_nll = ref_h = None
    rows = []
    for spec in ["f32/f32"] + [b for b in args.builds if b != "f32/f32"]:
        cache = os.path.join(args.out, spec.replace("/", "_"))
        if os.path.exists(cache + ".nll") and os.path.exists(cache + ".npz"):
            nll = np.loadtxt(cache + ".nll")
            z = np.load(cache + ".npz")
            clean = [z["c%d" % i] for i in range(len(z.files))]
            langs = np.concatenate([[l] * len(p) for (l, _), (_, p) in zip(seqs, cor)])
        else:
            enc = build(w, cfg, spec, stats)
            nll, langs = run_nll(enc, head, seqs, cor)
            clean = [enc.states(ids) for k, (_, ids) in enumerate(seqs) if k % 4 == 0]
            del enc
            np.savetxt(cache + ".nll", nll, fmt="%.6f")
            np.savez(cache + ".npz", **{"c%d" % i: c for i, c in enumerate(clean)})
        if ref_nll is None:
            ref_nll, ref_h = nll, clean
        cos = np.concatenate([(a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
                              for a, b in zip(clean, ref_h)])
        m, se, t = paired(nll - ref_nll)
        worst = max(((float((nll - ref_nll)[langs == l].mean()), l) for l in set(langs)))
        ci, cr = cos[initial], cos[~initial]
        row = dict(name=spec, nll=float(nll.mean()), d=float(m), se=float(se), t=float(t),
                   wi_min=float(ci.min()), wi_p1=float(np.percentile(ci, 1)), wi_under=float((ci < 0.99).mean()),
                   rest_min=float(cr.min()), rest_p1=float(np.percentile(cr, 1)), rest_under=float((cr < 0.99).mean()),
                   worst=[worst[1], worst[0]])
        rows.append(row)
        print("%-22s nll %.4f  d %+.4f +- %.4f  t %+6.2f | word-initial min %.4f p1 %.4f %.2f%%<0.99 | "
              "rest min %.4f p1 %.4f %.2f%%<0.99 | worst %s %+.4f"
              % (spec, row["nll"], m, se, t, row["wi_min"], row["wi_p1"], 100 * row["wi_under"],
                 row["rest_min"], row["rest_p1"], 100 * row["rest_under"], worst[1], worst[0]), flush=True)
        json.dump(rows, open(os.path.join(args.out, "table.json"), "w"), indent=1)


def cmd_tagger(args):
    import random
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    sys.path.insert(0, args.speakernames)
    from train import data                      # the chunker and labels the tagger was trained on
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    ex = data.load(args.chunks, tok)
    ex = random.Random(args.seed).sample(ex, min(args.limit, len(ex)))
    w, cfg = load_weights(args.checkpoint)
    stats = dict(np.load(args.actmax))
    print("%d chunks of %s (seed %d), %d tokens" % (len(ex), args.chunks, args.seed,
                                                    sum(len(e["ids"]) for e in ex)), flush=True)

    ref = AutoModel.from_pretrained(args.checkpoint, attn_implementation="eager", dtype=torch.float32).eval()
    f32 = Encoder(w, cfg)
    th = {n: (torch.from_numpy(W), None if b is None else torch.from_numpy(b)) for n, (W, b) in f32.heads.items()}
    dense, norm = torch.from_numpy(w["head.dense.weight"]), torch.from_numpy(w["head.norm.weight"])
    want = []
    for e in ex:
        with torch.no_grad():
            s = ref(input_ids=torch.tensor([e["ids"]])).last_hidden_state[0]
            z = torch.nn.functional.layer_norm(torch.nn.functional.gelu(s @ dense.T), (s.shape[1],), norm,
                                               None, cfg.get("norm_eps", 1e-5))
            want.append({n: (z @ W.T + (0 if b is None else b)).numpy() for n, (W, b) in th.items()})
    del ref

    for spec in ["f32/f32"] + args.builds:
        enc = f32 if spec == "f32/f32" else build(w, cfg, spec, stats)
        flips = np.zeros(4, int)            # span flips, span words, relation flips, relation words
        worst = 0.0
        for e, r in zip(ex, want):
            out = enc.logits(e["ids"])
            words = np.array([s != -100 for s in e["span"]])
            named = np.array([s > 0 for s in e["span"]])
            ps, pr = out["span"].argmax(-1), out["relation"].argmax(-1)
            flips += [(ps != r["span"].argmax(-1))[words].sum(), words.sum(),
                      (pr != r["relation"].argmax(-1))[named].sum(), named.sum()]
            worst = max(worst, *(float(np.abs(out[h] - r[h]).max()) for h in out))
        print("%-28s span flips %d / %d, relation flips %d / %d, max |d logit| %.3f"
              % (spec, flips[0], flips[1], flips[2], flips[3], worst), flush=True)


def cmd_logits(args):
    """`pinfer logits FILE TEXT`'s JSON from an emulated build, so a per-row
    file can be scored as a candidate before any of it is C: ids, pieces
    (U+2581 as a space, as pinfer prints them) and the heads in
    token_heads.json's order with their labels."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    spec = json.load(open(os.path.join(args.checkpoint, "token_heads.json")))
    w, cfg = load_weights(args.checkpoint)
    enc = build(w, cfg, args.build, dict(np.load(args.actmax)) if args.actmax else None)
    if enc.heads is None:
        raise SystemExit("%s: no head.dense and token_heads.* to run" % args.checkpoint)

    def one(text):
        ids = tok(text)["input_ids"]
        out = enc.logits(ids)
        pieces = [p.replace("▁", " ") for p in tok.convert_ids_to_tokens(ids)]
        heads = [{"name": h["name"], "labels": h["labels"],
                  "logits": [[float(v) for v in row] for row in out[h["name"]]]} for h in spec["heads"]]
        return json.dumps({"ids": ids, "pieces": pieces, "heads": heads}, ensure_ascii=False)

    if args.jsonl:
        for line in open(args.jsonl, encoding="utf-8"):
            if line.strip():
                print(one(json.loads(line)["text"]), flush=True)
    else:
        print(one(args.text))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "nll"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True, help="Belebele's jsonl files (tests/mmbertquant.py)")
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--langs", default=",".join(mq.LANGS))
        p.add_argument("--actmax", default=os.path.join(HERE, "mmbert", "actmax.npz"))
    c = sub.choices["check"]
    c.add_argument("--pinfer-nll", required=True, help="a tests/mmbertquant.py --out directory")
    c.add_argument("--f32-name", default="f32")
    c.add_argument("--q8-name", default="eq60_q8_0", help="its equalized q8_0 file, fp32 K/V")
    c.add_argument("--limit", type=int, default=48, help="sequences")
    n = sub.choices["nll"]
    n.add_argument("--out", required=True)
    n.add_argument("builds", nargs="+", help="body/table[/eq[ALPHA]], body f32|q8_0|pk8, table f32|q8_0|q8r")
    t = sub.add_parser("tagger")
    t.add_argument("--checkpoint", required=True)
    t.add_argument("--actmax", required=True, help="tests/mmbertcalib.py on this checkpoint")
    t.add_argument("--speakernames", required=True, help="the tagger's repo, for train/data.py")
    t.add_argument("--chunks", required=True, help="a tier_a jsonl the checkpoint was not trained on")
    t.add_argument("--limit", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("builds", nargs="+", help="as nll's, and /dense=pk8 for head.dense as PK_Q8")
    g = sub.add_parser("logits", help="pinfer logits' JSON from an emulated build")
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--actmax", help="tests/mmbertcalib.py on this checkpoint, for an /eq build")
    g.add_argument("--jsonl", help='one {"text": ...} a line in, one JSON object a line out')
    g.add_argument("build", help="as tagger's, e.g. pk8/q8r/eq0.4/dense=pk8 (per-row, the measured α)")
    g.add_argument("text", nargs="?")
    args = ap.parse_args()
    {"check": cmd_check, "nll": cmd_nll, "tagger": cmd_tagger, "logits": cmd_logits}[args.cmd](args)


if __name__ == "__main__":
    main()
