"""IBM Granite 4.x dense: the llama block, plus four scalars folded into weights.

`GraniteForCausalLM` is `arch/llama.c` exactly — RMSNorm pre-norm, grouped-query
attention, HuggingFace's split-half RoPE over the whole head, SwiGLU, no q/k
norm, no biases, plain `w` RMSNorm — with four scalars that
`modeling_granite.py` applies at runtime:

    x      = E[t] * mu_e                          mu_e = embedding_multiplier
    scores = q k^T * alpha                        alpha = attention_multiplier,
                                                  replacing 1/sqrt(head_dim)
    x      = x + mu_r * wo(attn)                  mu_r = residual_multiplier,
    x      = x + mu_r * w_down(ffn)               on *both* residual adds
    logits = lm_head(rmsnorm(x, w_final)) / s     s = logits_scaling

`alpha` is 1/head_dim, not 1/sqrt(head_dim): 0.015625 = 1/64 on the 3B. Reading
it as the usual scale produces plausible-looking and wrong output.

None of the four is a new op, and none of them reaches the engine: they are a
change of variables on weights the engine already reads.

The algebra
-----------
Write the folded model's residual stream as `x' = c * x` for one constant `c`
chosen below, and ask what weights make the plain llama block produce it.

RMSNorm is **scale invariant** — `rmsnorm(c*x, w) = rmsnorm(x, w)` for c > 0 —
so every `h` inside a layer, and therefore q, k, v, gate and up, is unchanged
by `c`. That is the whole reason a residual-stream rescale is free, and it is
what makes `mu_e` and `s` movable at all. Matching term by term:

  * embedding.   x'_0 = c*mu_e*E[t] must be the folded embedding's row, so
                 E' = c * mu_e * E.
  * residuals.   the stream gains `c*mu_r*wo(attn)`, and the engine adds
                 `wo'(attn)` bare, so wo' = c*mu_r*wo and w_down' = c*mu_r*w_down.
  * attention.   `pn_attn` applies 1/sqrt(head_dim) itself, so wq' =
                 alpha*sqrt(head_dim)*wq gives back exactly `alpha`. q feeds
                 nothing but the score, and RoPE is linear, so this is exact.
  * lm_head.     the final norm eats `c`, so the engine computes
                 `lm_head'(rmsnorm(x, w_final))` and we need lm_head' =
                 lm_head / s. Note this is independent of `c`.
  * eps.         `rmsnorm` is only scale invariant up to its epsilon:
                 `c*x / sqrt(mean(c^2 x^2) + eps)` is `x / sqrt(mean(x^2) +
                 eps/c^2)`. So the folded file records **eps' = c^2 * eps**,
                 and then the identity is exact rather than nearly so. Every
                 norm in the model reads the same `rms_eps` and every one of
                 them sees the same c-scaled stream, so one rescaled epsilon
                 serves all of them. On granite-4.0-1b, c = 1/96 and skipping
                 this would leave eps 9216x too large against a stream whose
                 mean square is ~1e-5: not a rounding error, a different model.

The tied-embedding case, and where `s` goes
-------------------------------------------
Take c = 1 always. The logits divisor `s` folds into the FINAL NORM WEIGHT
rather than into the head: the head reads `rmsnorm(x, w_final) = x_hat *
w_final`, so `w_final' = w_final / s` divides every logit by `s` exactly and
leaves the head matrix untouched. When `tie_word_embeddings` is true the one
matrix must be the embedding, E' = mu_e * E, and the head reads through
`w_final' = w_final / (mu_e * s)`, which cancels the mu_e on the way out:

    lm_head'(x_hat * w_final') = (mu_e*E)(x_hat * w_final/(mu_e*s)) = E(x_hat*w_final)/s.

Exact, and the residual stream is the checkpoint's own. (The first version of
this fold rescaled the stream by c = 1/(mu_e*s) instead, which is also exact
in float and was fine for q4_1 - a per-tensor scalar moves d and m, not the
integers - but it put wo and w_down at c*mu_r, 0.0055 on the 350m and 0.0023
on the 1b, and a K-quant's fp16 super-scale sits a further 63x (Q4_K) or
4096x (Q6_K) below the weights. Every super-scale of both models landed in
fp16's subnormals with single-digit representable steps; granite-4.0-1b at
q4_k measured perplexity 1760. The norm vector was the degree of freedom the
algebra overlooked.)

and there is exactly one fold: E' = E/s, wo' = w_down' = mu_r/(mu_e*s) * w,
eps' = eps/(mu_e*s)^2. It is exact, so the tie survives; untying and writing a
separately scaled lm_head would cost another vocab x hidden matrix (208 MB at
q8_0 on granite-4.0-1b) and buy nothing. Every scale here is uniform over a
whole matrix, and both quantized row layouts carry a per-row scale, so folding
costs no precision either: `d` and `m` move, the integers do not.

With c = 1 the .pnf's residual stream is HuggingFace's own, so a steering
vector taken from `transformers` hidden states applies to the converted file
as it is. (Files converted before 2026-09-16 with the old tied fold carried a
stream `1/(mu_e*s)` times HF's; a vector for one of those needs that factor.)

What the models are
-------------------
Granite 4.2 (`GraniteForCausalLM`, Sep 2026) is the current dense line; 4.1 is
the same geometry with all four scalars non-trivial and a tied lm_head.

The Granite 4.0 dense models — `granite-4.0-350m`, `granite-4.0-1b` (the
"Nano" tier) and `granite-4.0-micro` — declare `GraniteMoeHybridForCausalLM`
instead, and are neither hybrid nor MoE: `layer_types` is all-attention,
`num_local_experts` is 0 (so `block_sparse_moe` is not even constructed) and
`position_embedding_type` is "rope". They are the same dense block under two
different tensor names: the SwiGLU's gate and up ship fused as one
`shared_mlp.input_linear` of 2*intermediate rows, gate first, and `w_down` is
called `shared_mlp.output_linear`. Splitting that is the converter's job, the
way it already splits Spark's fused qkv.

The hybrids (`granite-4.0-h-*`), whose `layer_types` name real Mamba-2 layers,
and the real MoE members (`h-tiny`, `h-small`) are a different architecture and
are refused here.
"""
from __future__ import annotations

import json
import math
import os

# model_type values that mean "a Granite 4 dense block"
DENSE_TYPES = ("granite",)
HYBRID_TYPES = ("granitemoehybrid",)


def is_granite(cfg):
    """True for a config this module knows how to fold. A `granitemoehybrid`
    qualifies only when every layer is attention and no expert exists; anything
    else in that family is a Mamba-2 hybrid or a real MoE and is not llama."""
    mt = (cfg.get("model_type") or "").lower()
    archs = " ".join(cfg.get("architectures") or []).lower()
    if mt in DENSE_TYPES or "graniteforcausallm" in archs:
        return True
    if mt in HYBRID_TYPES or "granitemoehybrid" in archs:
        return dense_hybrid(cfg)
    return False


def dense_hybrid(cfg):
    """A `granitemoehybrid` config with no mamba layer and no expert."""
    types = cfg.get("layer_types") or []
    return (bool(types) and all(t == "attention" for t in types)
            and int(cfg.get("num_local_experts", 0) or 0) == 0)


def fused_mlp(cfg):
    """Whether the SwiGLU ships as one `shared_mlp.input_linear` matrix."""
    mt = (cfg.get("model_type") or "").lower()
    archs = " ".join(cfg.get("architectures") or []).lower()
    return mt in HYBRID_TYPES or "granitemoehybrid" in archs


# the fused [2*intermediate, hidden] matrix, and which half is which
FUSED_MLP = "shared_mlp.input_linear.weight"
FUSED_DOWN = "shared_mlp.output_linear.weight"
FUSED_HALF = {"w_gate": 0, "w_up": 1}


def check(cfg, path=""):
    """Refuse what looks like Granite but is not this block. The messages name
    the reason rather than the shape that failed, because the shape is a
    symptom."""
    mt = (cfg.get("model_type") or "").lower()
    if mt in HYBRID_TYPES and not dense_hybrid(cfg):
        types = cfg.get("layer_types") or []
        n_mamba = sum(1 for t in types if t != "attention")
        raise SystemExit(
            "%s: %s has %d non-attention layer(s) and %d expert(s) — this is the "
            "Mamba-2 hybrid, which needs a mamba2 op the engine does not have. "
            "The dense members are granite-4.0-350m, granite-4.0-1b, "
            "granite-4.1-3b and granite-4.2-3b."
            % (path or "config.json", mt, n_mamba,
               int(cfg.get("num_local_experts", 0) or 0)))
    if cfg.get("hidden_act", "silu") != "silu":
        raise SystemExit("granite: hidden_act=%r is not SwiGLU" % cfg.get("hidden_act"))
    pe = cfg.get("position_embedding_type", "rope")
    if pe != "rope":
        raise SystemExit("granite: position_embedding_type=%r — the engine's llama "
                         "block always rotates" % pe)


def scalars(cfg):
    """The four, with the defaults `modeling_granite.py` itself uses."""
    hidden, n_heads = cfg["hidden_size"], cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim") or hidden // n_heads
    alpha = cfg.get("attention_multiplier")
    return dict(mu_e=float(cfg.get("embedding_multiplier", 1.0)),
                alpha=(1.0 / math.sqrt(head_dim)) if alpha is None else float(alpha),
                mu_r=float(cfg.get("residual_multiplier", 1.0)),
                s=float(cfg.get("logits_scaling", 1.0)),
                head_dim=head_dim)


class Fold:
    """The per-tensor multipliers and the rescaled epsilon. See the module
    docstring for where each one comes from."""

    def __init__(self, cfg, eps):
        sc = scalars(cfg)
        self.mu_e, self.alpha = sc["mu_e"], sc["alpha"]
        self.mu_r, self.s = sc["mu_r"], sc["s"]
        self.tied = bool(cfg.get("tie_word_embeddings", False))
        # The residual stream is NOT rescaled (c = 1), for every model. The
        # logits divisor `s` - and, when the lm_head is the embedding, the
        # `mu_e` the embedding rows must carry - go into the FINAL NORM
        # WEIGHT, an f32 vector the head reads through:
        #   logits = lm_head'(x_hat * w_final')
        #          = (mu_e*E)(x_hat * w_final / (mu_e*s))   [tied]
        #          = E(x_hat * w_final) / s                    exactly.
        # Until 2026-09-16 the tied case rescaled the whole stream by
        # c = 1/(mu_e*s) instead, which put wo and w_down at c*mu_r = 0.0055
        # (350m) and 0.0023 (1b). Exact in float, invariant for q4_1 - and
        # ruinous for the K-quants, whose fp16 super-scale is a further 63x
        # (Q4_K) or 4096x (Q6_K) below the weights: every super-scale of both
        # models landed in fp16's subnormals with single-digit representable
        # steps, and granite-4.0-1b at q4_k measured perplexity 1760. The
        # norm vector is the degree of freedom the old algebra overlooked.
        self.c = 1.0
        self.embedding = self.mu_e
        self.lm_head = self.mu_e if self.tied else 1.0     # the tied head IS the embedding
        self.final_norm = 1.0 / (self.mu_e * self.s) if self.tied else 1.0 / self.s
        self.wq = self.alpha * math.sqrt(sc["head_dim"])
        self.wo = self.w_down = self.mu_r
        self.eps = eps

    def describe(self):
        return ("  granite scalars: embedding x%g, attention x%g, residual x%g, "
                "logits /%g\n"
                "  folded: embedding x%.6g, wq x%.6g, wo and w_down x%.6g, "
                "lm_head x%.6g, final_norm x%.6g, rms_eps unchanged%s"
                % (self.mu_e, self.alpha, self.mu_r, self.s,
                   self.embedding, self.wq, self.wo, self.lm_head, self.final_norm,
                   "  (tied: the lm_head is the embedding)" if self.tied else ""))


def bos_id(cfg, path):
    """Granite's templates open their own scaffolding and its tokenizers set
    `add_bos_token: false`, so the file records no bos to prepend. The id in
    config.json is still the right one to *stop* on, and `stop_tokens` gets it
    from eos_token_id."""
    tc = os.path.join(path, "tokenizer_config.json")
    if os.path.exists(tc):
        if json.load(open(tc)).get("add_bos_token"):
            return cfg.get("bos_token_id")
    return None
