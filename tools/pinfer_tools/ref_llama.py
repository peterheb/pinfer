"""The float64 numpy reference forward for the llama architecture.

This exists to answer one question: is the engine's forward pass *right*? A
perplexity that looks plausible is not evidence of it — a subtly wrong RoPE
convention or a transposed projection still produces fluent text and a loss in
the right ballpark. So this computes the same thing the slow way, in float64,
and the engine is required to agree with it token for token.

Two modes, and both are needed:

    pinfer-tools ref model.pnf --ids 0,130072,8448,220 --top 5
        from the .pnf's own quantized weights, dequantized to float64. This is
        the one the engine is checked against: it isolates "did the arithmetic
        go right" from "what did quantization cost", because both sides are
        looking at the same numbers.

    pinfer-tools ref model.pnf --hf-dir dl/MiniCPM5-1B --ids ... --top 5
        from the bf16 checkpoint, exactly. Comparing the two says what the
        quantization cost: on MiniCPM5-1B at q4_1 it moves logits by ~0.1 and
        leaves the argmax alone.

Token ids rather than text on purpose: it isolates the forward pass from the
tokenizer, which is checked separately.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import accel, granite, pnf, quant, rope, tokblob

ROW_CHUNK = 8192      # rows of a big matrix held in float64 at once


class Mat:
    """A weight matrix, fetched in row ranges so the 130k-row ones never land
    in float64 all at once.

    `get32` is the same rows as stored, before the float64 conversion, and
    `key` names the matrix across calls; a Mat that has both can be held on a
    GPU by ref_gpu. One built without them always runs in numpy."""

    def __init__(self, rows, cols, get, key=None, get32=None):
        self.rows, self.cols, self._get = rows, cols, get
        self.key, self.get32 = key, get32

    def get(self, r0=0, r1=None):
        return self._get(r0, self.rows if r1 is None else r1)

    def all(self):
        return self.get()


def linear(W: Mat, x: np.ndarray) -> np.ndarray:
    """x [T, cols] @ W.T -> [T, rows], in float64, W read in row chunks."""
    if W.key is not None and accel.device() is not None:
        from . import ref_gpu                   # imports torch
        return ref_gpu.linear(W, x, ROW_CHUNK)
    out = np.empty((x.shape[0], W.rows), np.float64)
    for r0 in range(0, W.rows, ROW_CHUNK):
        r1 = min(W.rows, r0 + ROW_CHUNK)
        out[:, r0:r1] = x @ W.get(r0, r1).T
    return out


# ------------------------------------------------------------- providers ---

def geometry(pr):
    """The param keys every attention architecture in the tree spells the same
    way. What is left over — RoPE settings, layer types, conv widths — differs
    per architecture and is read by that architecture's own `config`."""
    return dict(n_layers=pr["n_layers"], hidden=pr["hidden"], vocab=pr["vocab"],
                n_heads=pr["n_heads"], n_kv_heads=pr["n_kv_heads"],
                head_dim=pr["head_dim"], eps=pr["rms_eps"],
                tied=bool(pr["tie_embeddings"]))


class PnfWeights:
    """The .pnf's own weights, dequantized to float64 — what the engine holds."""

    def __init__(self, path):
        self.p = pnf.Pnf(path)
        self.path = os.path.abspath(path)
        self.name = self.p.name
        self.source = pnf.SRC_NAMES.get(self.p.quant_source, "?")
        self.cfg = self.config(self.p.params)
        self.tok = tokblob.parse(self.p.tok_blob())

    def config(self, pr):
        """Missing keys raise rather than default, the way the engine's `bind`
        does: a reference that quietly ran with theta 10000 because the file
        spelled it something else would agree with nothing.

        A .pnf never carries the Granite scalars: the converter folded all four
        into the weights and the epsilon, which is exactly the claim this
        reference is here to check, so the file is read as plain llama."""
        c = geometry(pr)
        c.update(theta=pr["rope_theta"], rope=rope.spec_from_params(pr),
                 qk_norm=bool(pr.get("qk_norm", 0)),
                 nope=int(pr.get("nope_interval", 0)),
                 norm_groups=int(pr.get("norm_groups", 1)),
                 mu_e=1.0, attn_scale=1.0 / np.sqrt(float(c["head_dim"])),
                 mu_r=1.0, logits_scaling=1.0, fused_mlp=False, inter=0)
        if "sliding_window" in pr:
            # Aion: each layer's kind, and the band a sliding layer turns,
            # which is the file's scaling unless rope_scale_full_only says
            # that scaling is the full layers' alone (core/model.c)
            plain = int(pr.get("rope_scale_full_only", 0))
            c.update(kinds=[int(pr["l%d.kind" % l]) for l in range(c["n_layers"])],
                     window=int(pr["sliding_window"]),
                     theta_sliding=pr["rope_theta_sliding"],
                     rope_sliding=rope.spec_from_config({}) if plain else c["rope"])
        return c

    def has(self, name):
        return self.p.has(name)

    def mat(self, name):
        d = self.p.by_name[name]
        rows, cols = d.rows, d.cols
        rb = pnf.row_bytes(d.type, cols)
        raw = self.p.raw(d)

        def get32(r0, r1):
            return quant.dequantize_rows(raw[r0 * rb:r1 * rb], d.type, r1 - r0, cols)
        return Mat(rows, cols, lambda r0, r1: get32(r0, r1).astype(np.float64),
                   (self.path, name), get32)

    def vec(self, name):
        return self.mat(name).all().reshape(-1)

    def embed(self, ids):
        d = self.p.by_name["embedding"]
        rb = pnf.row_bytes(d.type, d.cols)
        raw = self.p.raw(d)
        out = np.empty((len(ids), d.cols), np.float64)
        for i, t in enumerate(ids):
            out[i] = quant.dequantize_rows(raw[t * rb:(t + 1) * rb], d.type, 1, d.cols)[0]
        return out

    def piece(self, i):
        return tokblob.piece(self.tok, i).decode("utf-8", "replace")


class HfWeights:
    """The bf16 checkpoint, converted to float64 exactly (bf16 -> f32 is a shift)."""

    def __init__(self, path, cfg=None):
        from .convert import (Safetensors, detect_arch, llama_layer_kinds, nope_interval,
                              rope_theta_of)
        self.st = Safetensors(path)
        # `cfg` is the text model's config where config.json files it below
        # the top level (a VL checkpoint's text_config: ref_lfm2.HfWeights)
        if cfg is None:
            cfg = json.load(open(os.path.join(path, "config.json")))
        hidden = cfg["hidden_size"]
        n_heads = cfg["num_attention_heads"]
        head_dim = cfg.get("head_dim") or hidden // n_heads
        theta = rope_theta_of(cfg)
        # Aion's sliding and full layers, read from config.json as the
        # converter reads them; the subclasses' families keep their own
        lk = llama_layer_kinds(cfg, cfg["num_hidden_layers"], path) \
            if detect_arch(cfg) == "llama" else None
        if lk:
            theta = lk["theta"]
        # The checkpoint is the *unfolded* model, so the four Granite scalars
        # are applied here exactly where modeling_granite.py applies them. That
        # is the point of this comparison: the .pnf has them folded into its
        # weights, and the two are only allowed to agree if the fold is right.
        # Every other checkpoint leaves these at their neutral values.
        gs = granite.scalars(cfg) if granite.is_granite(cfg) else None
        self.cfg = dict(n_layers=cfg["num_hidden_layers"], hidden=hidden,
                        vocab=cfg["vocab_size"], n_heads=n_heads,
                        n_kv_heads=cfg.get("num_key_value_heads", n_heads),
                        head_dim=head_dim,
                        eps=cfg.get("rms_norm_eps", 1e-6),
                        theta=theta,
                        # straight from config.json, never from the .pnf
                        rope=lk["spec"] if lk else rope.spec_from_config(cfg, path),
                        qk_norm=self.st.has("model.layers.0.self_attn.q_norm.weight"),
                        nope=nope_interval(cfg, cfg["num_hidden_layers"]),
                        norm_groups=int(cfg.get("layernorm_num_groups", 1) or 1),
                        tied=bool(cfg.get("tie_word_embeddings", False)),
                        mu_e=gs["mu_e"] if gs else 1.0,
                        attn_scale=(gs["alpha"] if gs
                                    else 1.0 / np.sqrt(float(head_dim))),
                        mu_r=gs["mu_r"] if gs else 1.0,
                        logits_scaling=gs["s"] if gs else 1.0,
                        fused_mlp=bool(gs) and granite.fused_mlp(cfg),
                        inter=cfg["intermediate_size"])
        if lk:
            self.cfg.update(kinds=lk["kinds"], window=lk["window"],
                            theta_sliding=lk["theta_sliding"],
                            rope_sliding=rope.spec_from_config({}))
        self.name = cfg.get("_name_or_path", os.path.basename(os.path.abspath(path)))
        self.source = "bf16 checkpoint"
        self.path = path
        self._vocab = None

    NAMES = {"embedding": "model.embed_tokens.weight", "lm_head": "lm_head.weight",
             "final_norm": "model.norm.weight", "attn_norm": "input_layernorm.weight",
             "wq": "self_attn.q_proj.weight", "wk": "self_attn.k_proj.weight",
             "wv": "self_attn.v_proj.weight", "wo": "self_attn.o_proj.weight",
             "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
             "ffn_norm": "post_attention_layernorm.weight",
             "w_gate": "mlp.gate_proj.weight", "w_up": "mlp.up_proj.weight",
             "w_down": "mlp.down_proj.weight"}

    # Granite 4.0 Nano calls the SwiGLU something else and fuses gate and up
    # into one matrix of 2*intermediate rows, gate first.
    FUSED = {"w_gate": (granite.FUSED_MLP, 0), "w_up": (granite.FUSED_MLP, 1),
             "w_down": (granite.FUSED_DOWN, None)}

    def _hf(self, name):
        """The checkpoint's name for a canonical one, and the row range of it
        to read — (0, None) for everything but a fused half."""
        leaf, prefix = name, ""
        if "." in name and name.startswith("l"):
            l, leaf = name.split(".", 1)
            prefix = "model.layers.%d." % int(l[1:])
        if self.cfg["fused_mlp"] and leaf in self.FUSED:
            src, half = self.FUSED[leaf]
            if half is None:
                return prefix + src, 0, None
            inter = self.cfg["inter"]
            return prefix + src, half * inter, inter
        return (prefix + self.NAMES[leaf]) if prefix else self.NAMES[leaf], 0, None

    def has(self, name):
        return self.st.has(self._hf(name)[0])

    def mat(self, name):
        hf, off, nrows = self._hf(name)
        shape = self.st.shape(hf)
        rows, cols = (shape[0], shape[1]) if len(shape) > 1 else (1, shape[0])
        if nrows is not None:
            rows = nrows
        return hf_mat(self, hf, off, rows, cols)

    def vec(self, name):
        return self.mat(name).all().reshape(-1)

    def embed(self, ids):
        hf = self._hf("embedding")[0]
        return np.concatenate([self.st.rows(hf, t, t + 1) for t in ids]).astype(np.float64)

    def piece(self, i):
        if self._vocab is None:
            p = os.path.join(self.path, "tokenizer.json")
            self._vocab = {}
            if os.path.exists(p):
                tj = json.load(open(p))
                for s, k in tj["model"]["vocab"].items():
                    self._vocab[k] = s
                for a in tj.get("added_tokens", []):
                    self._vocab[a["id"]] = a["content"]
        s = self._vocab.get(i, "")
        raw = tokblob.bytelevel_decode(s)
        return (raw.decode("utf-8", "replace") if raw is not None else s)


def hf_mat(W, hf, off, rows, cols):
    """Rows [off, off + rows) of checkpoint tensor `hf` as a Mat."""
    def get32(r0, r1):
        return W.st.rows(hf, off + r0, off + r1)
    return Mat(rows, cols, lambda r0, r1: get32(r0, r1).astype(np.float64),
               (W.path, hf, off, rows), get32)


# --------------------------------------------------------------- forward ---

def rmsnorm(x, w, eps, groups=1):
    """RMSNorm over the last axis, or over each of `groups` equal slices of it.

    K2-Horizon splits the hidden row into `layernorm_num_groups` chunks and
    gives each its own scale; the weight stays full width and is applied after
    the chunks are put back together. `groups == 1` is left as the single
    expression it always was, so every other model's reference is unchanged
    down to the last bit."""
    if groups == 1:
        return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w
    shape = x.shape
    g = x.reshape(*shape[:-1], groups, shape[-1] // groups)
    g = g / np.sqrt((g * g).mean(-1, keepdims=True) + eps)
    return g.reshape(shape) * w


def rope_table(n, head_dim, theta, spec=None):
    """cos and sin for positions [0, n).

    `spec` is what `rope.spec_from_config` read out of the *checkpoint*. That
    is the point of this argument: an unscaled band is the only thing this
    function used to be able to build, so a `llama3` checkpoint converted as
    though it were plain agreed with the reference perfectly - both of them
    were wrong in the same way, and there was nothing in the tree that could
    have said so. `spec=None` is the unscaled band and computes the identical
    float64 array it always did."""
    return rope.cos_sin(spec or rope.spec_from_config({}), theta, head_dim, n)


def apply_rope(x, cos, sin):
    """x [T, H, D]; HuggingFace's split-half rotation, which is the convention
    the file format stores (llama.cpp's GGUF row permutation is undone by the
    converter precisely so this is the only convention in the tree)."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    co, si = cos[:, None, :], sin[:, None, :]
    return np.concatenate([a * co - b * si, b * co + a * si], axis=-1)


def attend(q, k, v, mask, scaled):
    """softmax(scaled(q k^T) + mask) v for every head: q [T, H, D], k and v
    [T, KV, D], each k/v head shared by H/KV query heads. `scaled` applies
    the score scale as the architecture writes it (a multiply here, a divide
    in spark), so each keeps its own rounding. -> [T, H * D]."""
    if accel.device() is not None:
        from . import ref_gpu                   # imports torch
        return ref_gpu.attend(q, k, v, mask, scaled)
    T, H, D = q.shape
    rep = H // k.shape[1]
    kh = np.transpose(np.repeat(k, rep, axis=1), (1, 0, 2))
    vh = np.transpose(np.repeat(v, rep, axis=1), (1, 0, 2))
    qh = np.transpose(q, (1, 0, 2))
    s = scaled(qh @ np.transpose(kh, (0, 2, 1))) + mask
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    p = e / e.sum(-1, keepdims=True)
    return np.transpose(p @ vh, (1, 0, 2)).reshape(T, H * D)


def forward(W, ids, hidden_states=False, steer=None, lora=None, head=True, imatrix=None):
    """Logits [T, vocab], and optionally the residual stream at every hook
    point, [n_layers + 1][T][hidden] — hs[0] is the embedding output and
    hs[l + 1] is the stream after layer l's FFN residual add, which is the
    single hook point of SPEC section 8.1 and HuggingFace's
    output_hidden_states[l + 1] for every l but the last: transformers runs
    the final norm before appending its last entry, so hs[n_layers] here is
    that entry's input rather than the entry itself. The hook point is the
    same place in both; only the reported tensor differs.

    `steer` is {layer: vector}, already multiplied by every scale, added at
    that hook point. `lora` is {canonical name: (A, B, alpha / rank)}, added
    after the matmul that tensor names — the same two places the engine
    applies them. `head=False` stops before the output projection, which is
    most of the work when only the hidden states are wanted, or only the
    importance matrix: `imatrix` is _imatrix_add's accumulator, and the
    head's entry in it is the head's input.
    """
    c = W.cfg
    T = len(ids)
    n_heads, n_kv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
    eps = c["eps"]
    # Granite's four scalars; 1.0, 1/sqrt(head_dim), 1.0 and 1.0 everywhere
    # else, which is the plain llama block.
    mu_e, mu_r = c.get("mu_e", 1.0), c.get("mu_r", 1.0)
    x = W.embed(ids) * mu_e
    cos, sin = rope_table(T, hd, c["theta"], c.get("rope"))
    scale = c.get("attn_scale", 1.0 / np.sqrt(float(hd)))
    nope = int(c.get("nope", 0))
    # how many groups a hidden-width norm splits into; 1 everywhere but
    # K2-Horizon. The per-head q/k norms below are never grouped by it.
    ng = int(c.get("norm_groups", 1))
    mask = np.triu(np.full((T, T), -np.inf), k=1)
    # Aion: a sliding layer sees its own position and the window - 1 before
    # it (transformers' sliding_window_causal mask, q - k < window), and
    # turns its own band
    kinds = c.get("kinds")
    if kinds:
        w = int(c["window"])
        mask_s = mask + np.tril(np.full((T, T), -np.inf), k=-w)
        cos_s, sin_s = rope_table(T, hd, c["theta_sliding"], c["rope_sliding"])
    hs = [x.copy()] if hidden_states else None

    def lin(name, h):
        if imatrix is not None:
            _imatrix_add(imatrix, name, h)
        y = linear(W.mat(name), h)
        if lora and name in lora:
            A, B, s = lora[name]
            y = y + s * ((h @ A.T) @ B.T)
        return y

    for l in range(c["n_layers"]):
        h = rmsnorm(x, W.vec("l%d.attn_norm" % l), eps, ng)
        q = lin("l%d.wq" % l, h).reshape(T, n_heads, hd)
        k = lin("l%d.wk" % l, h).reshape(T, n_kv, hd)
        v = lin("l%d.wv" % l, h).reshape(T, n_kv, hd)
        if c["qk_norm"]:
            # Qwen3-class: an RMSNorm per head, over head_dim, before RoPE
            q = rmsnorm(q, W.vec("l%d.q_norm" % l), eps)
            k = rmsnorm(k, W.vec("l%d.k_norm" % l), eps)
        # NoPE (SmolLM3): every `nope`th layer leaves q and k unrotated, so its
        # only sense of position is what the layers below it left in the stream.
        sliding = bool(kinds) and kinds[l] == 1
        if not (nope and (l + 1) % nope == 0):
            co, si = (cos_s, sin_s) if sliding else (cos, sin)
            q = apply_rope(q, co, si)
            k = apply_rope(k, co, si)

        o = attend(q, k, v, mask_s if sliding else mask, lambda s: s * scale)
        x = x + mu_r * lin("l%d.wo" % l, o)

        h = rmsnorm(x, W.vec("l%d.ffn_norm" % l), eps, ng)
        g = lin("l%d.w_gate" % l, h)
        u = lin("l%d.w_up" % l, h)
        act = (g / (1.0 + np.exp(-g))) * u                 # silu(gate) * up
        x = x + mu_r * lin("l%d.w_down" % l, act)

        # The hook point, and the only one: after the FFN residual add.
        if steer is not None and l in steer:
            x = x + steer[l]
        if hidden_states:
            hs.append(x.copy())

    out = "embedding" if c["tied"] else "lm_head"
    x = rmsnorm(x, W.vec("final_norm"), eps, ng)
    if imatrix is not None:
        _imatrix_add(imatrix, out, x)
    if not head:
        return (None, np.stack(hs)) if hidden_states else None
    logits = linear(W.mat(out), x)
    logits = logits / c.get("logits_scaling", 1.0)
    return (logits, np.stack(hs)) if hidden_states else logits


def _imatrix_add(acc, name, h):
    """Accumulate the mean square of the activation that multiplies each
    column of `name`: sum over positions of h^2, and the count."""
    e = acc.get(name)
    if e is None:
        acc[name] = [np.zeros(h.shape[1], np.float64), 0]
        e = acc[name]
    e[0] += (h * h).sum(axis=0)
    e[1] += h.shape[0]


def collect_imatrix(model, ids, hf_dir=None, chunk=512, max_chunks=32, hf_config=None, log=None):
    """Run `ids` through the reference in chunks and return {tensor name:
    float32 [cols]} - the importance an imatrix-weighted K-quant takes,
    exactly llama.cpp's definition (mean of the squared input activation per
    column, over a calibration text). Run from the bf16 checkpoint (`hf_dir`)
    so the statistics are the unquantized model's."""
    W = HfWeights(hf_dir) if hf_dir else PnfWeights(model)
    if hf_config:
        W.cfg["rope"] = rope_from_checkpoint(hf_config, W.cfg, verbose=False)
    acc = {}
    n = min(max_chunks, len(ids) // chunk)
    for i in range(n):
        forward(W, ids[i * chunk:(i + 1) * chunk], head=False, imatrix=acc)
        if log:
            log("  imatrix chunk %d/%d (%d tokens)" % (i + 1, n, (i + 1) * chunk))
    return {k: (v[0] / max(v[1], 1)).astype(np.float32) for k, v in acc.items()}


def load_adapters(model, steer_path=None, steer_scale=1.0, lora_path=None, pnf_for_lora=None):
    """The two runtime adapters, read from their files into the dicts `forward`
    takes. The .pna needs the base .pnf for its targets' shapes."""
    steer = lora = None
    if steer_path:
        hdr, entries = pnf.read_pnv(steer_path)
        steer = {}
        for layer, sc, v in entries:
            d = steer_scale * sc * v.astype(np.float64)
            steer[layer] = steer[layer] + d if layer in steer else d
    if lora_path:
        base = pnf_for_lora if pnf_for_lora is not None else pnf.Pnf(model)
        hdr, tg = pnf.read_pna(lora_path, base)
        lora = {n: (A.astype(np.float64), B.astype(np.float64), hdr["scale"])
                for n, (A, B) in tg.items()}
    return steer, lora


def rope_from_checkpoint(hf_dir, cfg, verbose=True):
    """The RoPE band this checkpoint asks for, checked against what the .pnf
    claims, and returned so the forward below rotates with it.

    This is what makes the reference able to fail. Read the band out of the
    .pnf and the reference is checking the engine against the converter's
    arithmetic, which is how `models/llama-3.2-*.pnf` carried an unscaled
    `llama3` table past every check in the tree: the file said theta 500000
    and no scaling, the reference built theta 500000 and no scaling, and the
    two agreed to the last bit while both were wrong. Read it out of
    `config.json` instead and a converter that dropped the scaling, an engine
    that ignored it, and a .pnf written before either was fixed all fail
    here."""
    path = hf_dir if os.path.isfile(hf_dir) else os.path.join(hf_dir, "config.json")
    hf = json.load(open(path))
    from .convert import llama_layer_kinds
    lk = llama_layer_kinds(hf, int(hf.get("num_hidden_layers", 0)), path) \
        if cfg.get("kinds") else None
    want = lk["spec"] if lk else rope.spec_from_config(hf, path)
    theta = lk["theta"] if lk else rope.theta_of(hf)
    if lk and (lk["kinds"] != cfg["kinds"] or lk["window"] != cfg["window"]
               or abs(lk["theta_sliding"] - float(cfg["theta_sliding"])) > 1e-6 * lk["theta_sliding"]
               or not rope.same(cfg["rope_sliding"], rope.spec_from_config({}))):
        raise SystemExit("ref: the file's layer kinds, window or sliding band are not %s's"
                         % path)
    if abs(theta - float(cfg["theta"])) > 1e-6 * max(1.0, abs(theta)):
        raise SystemExit("ref: %s says rope_theta %g, the file says %g"
                         % (path, theta, cfg["theta"]))
    have = cfg.get("rope") or rope.spec_from_config({})
    if not rope.same(have, want):
        raise SystemExit(
            "ref: the file's RoPE band is not the checkpoint's.\n"
            "  %s: %s\n  the file:    %s\n"
            "Every component of every rotation differs, at every position. "
            "Re-convert."
            % (os.path.basename(os.path.dirname(os.path.abspath(path))) or path,
               rope.describe(want, theta), rope.describe(have, theta)))
    if verbose:
        sys.stderr.write("ref: rope from %s: %s\n"
                         % (path, rope.describe(want, theta)))
    return want


def run(model, ids_s, top, arch=None, hf_dir=None, save_logits=None,
        steer=None, steer_scale=1.0, lora=None, save_hidden=None,
        all_logits=False, hf_config=None):
    ids = [int(t) for t in ids_s.split(",") if t.strip() != ""]
    if hf_dir or os.path.isdir(model):
        W = HfWeights(hf_dir or model)
        # A .pna stores no shapes, so even when the weights come from the
        # checkpoint the base .pnf named on the command line supplies them.
        base = pnf.Pnf(model) if (lora and not os.path.isdir(model)) else None
    else:
        W = PnfWeights(model)
        base = W.p
        if arch and arch != W.p.arch:
            raise SystemExit("%s is arch %r, not %r" % (model, W.p.arch, arch))
        if W.p.arch != "llama":
            raise SystemExit("ref: arch %r has no reference yet (llama only)" % W.p.arch)
    if hf_config:
        W.cfg["rope"] = rope_from_checkpoint(hf_config, W.cfg)
    elif W.cfg.get("rope", {}).get("kind"):
        # Not fatal, but say it: without --hf-config the band comes from the
        # file being checked, so this run cannot catch a converter that read
        # the checkpoint's rope_scaling wrong - only an engine that built the
        # band wrong.
        sys.stderr.write(
            "ref: rope from the .pnf (%s). Pass --hf-config <checkpoint> to "
            "take it from config.json instead.\n"
            % rope.describe(W.cfg["rope"], W.cfg["theta"]))
    sv, lv = load_adapters(model, steer, steer_scale, lora, base)
    out = forward(W, ids, hidden_states=save_hidden is not None, steer=sv, lora=lv)
    if save_hidden is not None:
        allo, hs = out
        np.save(save_hidden, hs.astype(np.float32))
    else:
        allo = out
    logits = allo[-1]
    if save_logits:
        np.save(save_logits, (allo if all_logits else logits).astype(np.float32))
    k = min(top, logits.shape[0])
    order = np.argsort(-logits)[:k]
    lse = float(np.log(np.exp(logits - logits.max()).sum()) + logits.max())
    out = {"model": W.name, "source": W.source, "n_tokens": len(ids),
           "top": [{"id": int(i), "logit": float(logits[i]),
                    "logprob": float(logits[i] - lse),
                    "prob": float(np.exp(logits[i] - lse)),
                    "piece": W.piece(int(i))} for i in order]}
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
    print()
    return 0
