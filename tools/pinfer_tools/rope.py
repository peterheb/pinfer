"""RoPE inverse frequencies, from the definition.

One module, used in three places that must not be allowed to drift:

  * the converter, to decide what a checkpoint's `rope_scaling` /
    `rope_parameters` - or a GGUF's `<arch>.rope.scaling.*` - means, and to
    refuse what the engine cannot build;
  * `ref_llama.py` and the other references, to build the frequency table
    the float64 forward rotates with;
  * `tests/kcheck`, which holds the same arithmetic written a third time in
    C, against `core/forward.c`'s `pn_build_rope`.

The important property is where the numbers come from. A reference that
reads the scaled frequencies out of the .pnf the converter wrote is checking
the engine against itself: that is exactly how an unscaled `llama3` table
survived in `models/llama-3.2-*.pnf` while every check passed. So
`spec_from_config` reads the *HuggingFace config*, and `inv_freq` derives the
band from it, and neither of them ever looks at a .pnf.

Four types, and the engine builds all four:

  default   inv_freq[i] = 1 / theta^(2i/dim), the original formulation.
  linear    every frequency divided by `factor`; position interpolation.
  llama3    the low-frequency end divided by `factor`, the high-frequency end
            left alone, and a smooth ramp between. Llama 3.1 and 3.2.
  yarn      the same split with the boundary derived from a rotation count
            rather than a wavelength, plus a multiplier on cos and sin.

Cross-checked against `transformers.modeling_rope_utils`
(`_compute_llama3_parameters`, `_compute_yarn_parameters`) by
`tests/ropecheck.py`, which is the only thing in the tree that imports
transformers for a number rather than for a tokenizer.
"""
from __future__ import annotations

import json
import math

import numpy as np

# Keep in step with pn_rope_kind in core/pinfer.h; the integer is what the
# .pnf's `rope_scale` param carries and what pn_build_rope switches on.
NONE, LINEAR, LLAMA3, YARN = 0, 1, 2, 3
KIND_ID = {"default": NONE, "linear": LINEAR, "llama3": LLAMA3, "yarn": YARN}
KIND_NAME = {v: k for k, v in KIND_ID.items()}

TWO_PI = 2.0 * math.pi


def nest(cfg):
    """The dict a checkpoint keeps its RoPE settings in, or {}.

    transformers 5 calls it `rope_parameters` and 4 called it `rope_scaling`,
    and a model may carry either beside or instead of a top-level
    `rope_theta`. Spark's `rope_parameters` is a dict of per-layer-type dicts
    with no settings of its own at the top, which is why a nest without a
    `rope_theta` and without a `rope_type` reads as nothing here."""
    for key in ("rope_parameters", "rope_scaling"):
        n = cfg.get(key)
        if isinstance(n, dict) and ("rope_theta" in n or "rope_type" in n
                                    or "type" in n):
            return n
    return {}


def theta_of(cfg, default=10000.0):
    """`rope_theta`, wherever this checkpoint keeps it.

    K2-Horizon records it only inside `rope_parameters`; reading the top
    level alone would take the 10000.0 default and be quietly wrong."""
    return float(nest(cfg).get("rope_theta", cfg.get("rope_theta", default)))


def type_of_nest(n):
    """The type a settings dict names. transformers 4 spelled the key `type`
    and 5 spells it `rope_type`; an absent one means the original band."""
    return str(n.get("rope_type") or n.get("type") or "default").lower()


def type_of(cfg):
    return type_of_nest(nest(cfg))


def proportional_lanes(head_dim, rot_dim):
    """The lane order that turns transformers' "proportional" rope into core's
    partial rotary. Proportional rotates pairs (i, i + head_dim/2) for
    i < rot_dim/2 and leaves the rest; core rotates pairs (i, i + rot_dim/2) of
    the first rot_dim lanes. So lanes head_dim/2 .. head_dim/2 + rot_dim/2
    move down to rot_dim/2 .. rot_dim, and the unrotated lanes follow in
    order. new lane j = old lane perm[j]; q and k both take it, so every
    attention logit is the same sum in another order. Gemma 4's full layers
    and LFM3's take it (convert_gemma4_chat_hf, arch_lfm2)."""
    half, rh = head_dim // 2, rot_dim // 2
    return (list(range(rh)) + list(range(half, half + rh))
            + list(range(rh, half)) + list(range(half + rh, head_dim)))


class Unsupported(Exception):
    """A RoPE this engine does not build. The converter turns it into the
    SystemExit the user sees; the tests catch it as an exception."""


def spec_from_config(cfg, where="config.json"):
    """The scaling spec a checkpoint asks for, or raise `Unsupported`.

    Nothing downstream of a wrong inv_freq looks broken: the model still
    generates fluent text, the perplexity of a short file is still plausible,
    and a reference that read the same theta out of the same .pnf agreed with
    the engine. So an unrecognised type is a silent wrong answer, and this is
    the one place it can be caught."""
    n = nest(cfg)
    rtype = type_of_nest(n)
    s = dict(kind=NONE, factor=1.0, low_freq=0.0, high_freq=0.0,
             beta_fast=0.0, beta_slow=0.0, attn_factor=1.0,
             orig_ctx=0, truncate=1)

    if rtype == "default":
        return s

    if rtype == "linear":
        # Position interpolation (Chen et al. 2023): p -> p / factor, which is
        # the same table as every frequency divided by factor. A factor of 1
        # is the unscaled table and is what several configs write to mean
        # "none", so it stays kind NONE and the bits do not move.
        f = float(n.get("factor", 1.0))
        if f == 1.0:
            return s
        s.update(kind=LINEAR, factor=f)
        return s

    if rtype == "llama3":
        for k in ("factor", "low_freq_factor", "high_freq_factor"):
            if n.get(k) is None:
                raise Unsupported("%s: rope_type='llama3' without %r" % (where, k))
        lo, hi = float(n["low_freq_factor"]), float(n["high_freq_factor"])
        if hi <= lo:
            raise Unsupported("%s: llama3 high_freq_factor %g must exceed "
                              "low_freq_factor %g" % (where, hi, lo))
        s.update(kind=LLAMA3, factor=float(n["factor"]), low_freq=lo,
                 high_freq=hi, orig_ctx=int(orig_ctx(cfg, n, where)))
        return s

    if rtype == "yarn":
        f = n.get("factor")
        if f is None:
            raise Unsupported("%s: rope_type='yarn' without 'factor'" % where)
        for k in ("mscale", "mscale_all_dim", "short_factor", "long_factor"):
            if n.get(k) is not None:
                raise Unsupported(
                    "%s: yarn with %r=%r. Only the plain YaRN band is built: "
                    "beta_fast/beta_slow/factor/attention_factor/truncate."
                    % (where, k, n[k]))
        prf = n.get("partial_rotary_factor")
        if prf is not None and float(prf) != 1.0:
            raise Unsupported("%s: partial_rotary_factor %g rotates only part "
                              "of each head; pn_rope rotates all of it."
                              % (where, float(prf)))
        f = float(f)
        s.update(kind=YARN, factor=f,
                 beta_fast=float(n.get("beta_fast") or 32),
                 beta_slow=float(n.get("beta_slow") or 1),
                 attn_factor=float(n["attention_factor"])
                 if n.get("attention_factor") is not None else default_mscale(f),
                 orig_ctx=int(orig_ctx(cfg, n, where)),
                 truncate=1 if n.get("truncate", True) else 0)
        if s["beta_fast"] <= s["beta_slow"]:
            raise Unsupported("%s: yarn beta_fast %g must exceed beta_slow %g"
                              % (where, s["beta_fast"], s["beta_slow"]))
        return s

    raise Unsupported(
        "%s: rope_type=%r is not one this engine builds.\n"
        "core/forward.c's pn_build_rope builds default, linear, llama3 and "
        "yarn. %r reshapes the band some other way, and a file converted as "
        "though it did not is wrong in every component it touches, at every "
        "position, while still producing fluent text.\n"
        "The settings found were: %s"
        % (where, rtype, rtype, json.dumps(n, sort_keys=True)))


def orig_ctx(cfg, n, where):
    """`original_max_position_embeddings`, the length the band is measured in.

    transformers lets it sit outside the nest and gives *that* copy priority
    (Phi-3 and K2-Horizon both write it twice), then falls back to
    `max_position_embeddings` when it is absent altogether."""
    v = cfg.get("original_max_position_embeddings")
    if v is None:
        v = n.get("original_max_position_embeddings")
    if v is None:
        v = cfg.get("max_position_embeddings")
    if v is None:
        raise Unsupported("%s: no original_max_position_embeddings and no "
                          "max_position_embeddings to fall back on" % where)
    return int(v)


def default_mscale(factor, mscale=1.0):
    """YaRN's suggested attention multiplier when the config omits it."""
    if factor <= 1:
        return 1.0
    return 0.1 * mscale * math.log(factor) + 1.0


# ------------------------------------------------------------ the table ---

def base_inv_freq(theta, dim):
    """1 / theta^(2i/dim), in float64, for i in [0, dim/2)."""
    return 1.0 / (float(theta) ** (np.arange(dim // 2, dtype=np.float64)
                                   * 2.0 / float(dim)))


def inv_freq(spec, theta, dim):
    """The inverse frequencies the model was trained with, float64.

    `spec` is what `spec_from_config` returned. The arithmetic below is the
    definition, not a transcription of anyone's tensor code; `tests/ropecheck.py`
    is what says it agrees with transformers."""
    return band(spec, base_inv_freq(theta, dim), theta, dim)


def band(spec, f, theta, dim):
    """`inv_freq` with the unscaled table handed in.

    Split out so a test can push a deliberately roughened base through the
    same scaling and see how far the answer moves: llama3's ramp divides by
    `high - low` and yarn's by `high - low` in index units, so both amplify
    an error in the input, and "how much" is a number rather than a guess."""
    kind = spec["kind"]
    if kind == NONE:
        return f
    if kind == LINEAR:
        return f / spec["factor"]
    if kind == LLAMA3:
        return _llama3(f, spec)
    if kind == YARN:
        return _yarn(f, spec, theta, dim)
    raise Unsupported("rope kind %r" % (kind,))


def _llama3(f, s):
    """Llama 3.1/3.2's band.

    A frequency's wavelength says how many positions one full rotation takes.
    Wavelengths shorter than the pretraining window are already seen many
    times over during training and are left alone; wavelengths longer than it
    never complete a turn, so they are stretched by `factor` exactly as
    position interpolation would. Between the two the two treatments are
    mixed linearly in `orig / wavelen`, which is the number of turns that
    frequency makes across the pretraining window.

    `factor` divides the *low*-frequency dimensions, which is why this is not
    a long-context-only correction: on Llama-3.2 it moves 17 of 32
    frequencies and the rotation is visibly different by position 128."""
    factor, lo, hi, orig = s["factor"], s["low_freq"], s["high_freq"], s["orig_ctx"]
    wavelen = TWO_PI / f
    lo_wavelen, hi_wavelen = orig / lo, orig / hi
    out = np.where(wavelen > lo_wavelen, f / factor, f)
    smooth = (orig / wavelen - lo) / (hi - lo)
    smoothed = (1.0 - smooth) * out / factor + smooth * out
    medium = ~(wavelen < hi_wavelen) & ~(wavelen > lo_wavelen)
    return np.where(medium, smoothed, out)


def _yarn(f, s, theta, dim):
    """YaRN's band (Peng et al. 2023, arXiv:2309.00071).

    The same extrapolate/interpolate split as llama3, but the boundary is set
    by a *rotation count*: beta_fast turns across the pretraining window is
    where extrapolation is still safe, beta_slow turns is where interpolation
    must take over, and the dimension indices those counts fall at are found
    by inverting the wavelength formula. The ramp runs over the index, not
    over the wavelength.

    Two details are load-bearing and both come from the reference
    implementation rather than the paper: the range is clamped to
    `[0, dim - 1]` and not to `[0, dim/2 - 1]`, even though there are only
    dim/2 frequencies; and `truncate` rounds the two ends outwards to whole
    indices before the clamp."""
    factor, orig = s["factor"], s["orig_ctx"]
    lg = 2.0 * math.log(float(theta))

    def corr_dim(rot):
        return dim * math.log(orig / (rot * TWO_PI)) / lg

    low, high = corr_dim(s["beta_fast"]), corr_dim(s["beta_slow"])
    if s["truncate"]:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0.0), min(high, dim - 1.0)
    if low == high:
        high += 0.001                       # prevent a zero-width ramp
    ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / (high - low),
                   0.0, 1.0)
    # ramp 0 at the fast end: pure extrapolation, the unscaled frequency.
    # ramp 1 at the slow end: pure interpolation, the frequency over `factor`.
    return f / factor * ramp + f * (1.0 - ramp)


def cos_sin(spec, theta, dim, n, p0=0):
    """The table `core/forward.c` builds: cos and sin for positions
    [p0, p0 + n), with YaRN's `attention_factor` already folded in.

    That multiplier belongs on cos and sin and nowhere else. transformers
    writes `cos = emb.cos() * attention_scaling` and the same for sin, so it
    scales the rotated q *and* the rotated k, and an attention logit ends up
    multiplied by attention_factor **squared**. Folding it into wq alone -
    the obvious-looking alternative - would apply the square root of the
    intended correction."""
    f = inv_freq(spec, theta, dim)
    ang = (np.arange(p0, p0 + n, dtype=np.float64))[:, None] * f[None, :]
    a = spec.get("attn_factor", 1.0)
    return np.cos(ang) * a, np.sin(ang) * a


# ------------------------------------------------------------------ GGUF ---

# What llama.cpp calls the same settings. Two spellings are live for the four
# YaRN-only keys - the older bare one and the `yarn_` one a 2025 llama.cpp
# writes - so both are read; the K2-Horizon GGUFs use the `yarn_` set.
GGUF_SCALING = {
    "type": "rope_type",
    "factor": "factor",
    "original_context_length": "original_max_position_embeddings",
    "attn_factor": "attention_factor",
    "yarn_attn_factor": "attention_factor",
    "beta_fast": "beta_fast",
    "yarn_beta_fast": "beta_fast",
    "beta_slow": "beta_slow",
    "yarn_beta_slow": "beta_slow",
    "low_freq_factor": "low_freq_factor",
    "high_freq_factor": "high_freq_factor",
    "finetuned": None,                  # a provenance flag, not a band setting
}


def spec_from_gguf(kv, prefix, where=""):
    """The scaling spec a GGUF asks for, or raise `Unsupported`.

    The settings are rewritten into the shape a config.json has and handed to
    `spec_from_config`, rather than interpreted here. That is the point: the
    GGUF path and the checkpoint path cannot decide two different things about
    one band, which is the disagreement `ref --hf-config` exists to find.

    A `rope.scaling.*` key that is not in the table above is refused rather
    than read past. llama.cpp's `yarn_ext_factor` is the one that matters -
    it mixes the YaRN ramp away towards plain interpolation, and a file
    converted as though it were absent rotates differently at every position
    while still producing fluent text.

    llama.cpp has no key for `truncate`; its own YaRN rounds the two ends of
    the ramp outwards unconditionally, which is what truncate=1 means here,
    and that is `spec_from_config`'s default."""
    nest, unknown = {}, []
    tag = "%s.rope.scaling." % prefix
    for key, val in kv.items():
        if not key.startswith(tag):
            continue
        name = key[len(tag):]
        if name not in GGUF_SCALING:
            unknown.append(key)
            continue
        field = GGUF_SCALING[name]
        if field is None:
            continue
        nest[field] = str(val) if field == "rope_type" else float(val)
    if unknown:
        raise Unsupported(
            "%s: rope scaling key(s) this reader does not know: %s. Each one "
            "reshapes the band some way, and adding it means deciding what it "
            "does to inv_freq - not giving it a name."
            % (where or prefix, ", ".join(sorted(unknown))))
    if "original_max_position_embeddings" in nest:
        nest["original_max_position_embeddings"] = int(nest["original_max_position_embeddings"])
    if not nest.get("rope_type"):
        return spec_from_config({}, where)
    cfg = {"rope_scaling": nest}
    ctx = kv.get("%s.context_length" % prefix)
    if ctx is not None:
        cfg["max_position_embeddings"] = int(ctx)   # what `orig_ctx` falls back on
    return spec_from_config(cfg, where or prefix)


# ----------------------------------------------------------- .pnf params ---

# The engine reads these; every one is optional and absent means "unscaled",
# so a file written before any of this existed builds the identical table.
PARAMS_U32 = (("rope_scale", "kind"), ("rope_orig_ctx", "orig_ctx"),
              ("rope_truncate", "truncate"))
PARAMS_F32 = (("rope_factor", "factor"), ("rope_low_freq", "low_freq"),
              ("rope_high_freq", "high_freq"), ("rope_beta_fast", "beta_fast"),
              ("rope_beta_slow", "beta_slow"), ("rope_attn_factor", "attn_factor"))


def write_params(b, spec):
    """Emit the spec into a Build. Nothing is written for an unscaled model,
    which is what keeps every existing file byte-identical."""
    if spec["kind"] == NONE:
        return
    for key, field in PARAMS_U32:
        b.u32(key, int(spec[field]))
    for key, field in PARAMS_F32:
        b.f32(key, float(spec[field]))


def spec_from_params(pr):
    """Read a spec back out of a .pnf's params.

    Used by the reference only to *describe* what the file claims, and by
    `ref_llama --hf-config` to check that claim against the checkpoint. It is
    deliberately not the path that produces the frequencies a conversion is
    verified with: that would be the same circularity this module exists to
    break."""
    kind = int(pr.get("rope_scale", NONE))
    s = dict(kind=kind, factor=float(pr.get("rope_factor", 1.0)),
             low_freq=float(pr.get("rope_low_freq", 0.0)),
             high_freq=float(pr.get("rope_high_freq", 0.0)),
             beta_fast=float(pr.get("rope_beta_fast", 0.0)),
             beta_slow=float(pr.get("rope_beta_slow", 0.0)),
             attn_factor=float(pr.get("rope_attn_factor", 1.0)),
             orig_ctx=int(pr.get("rope_orig_ctx", 0)),
             truncate=int(pr.get("rope_truncate", 1)))
    return s


def describe(spec, theta):
    if spec["kind"] == NONE:
        return "theta %g, no scaling" % theta
    if spec["kind"] == LINEAR:
        return "theta %g, linear factor %g" % (theta, spec["factor"])
    if spec["kind"] == LLAMA3:
        return ("theta %g, llama3 factor %g, low %g, high %g, orig ctx %d"
                % (theta, spec["factor"], spec["low_freq"], spec["high_freq"],
                   spec["orig_ctx"]))
    return ("theta %g, yarn factor %g, beta %g/%g, orig ctx %d, "
            "attn factor %.12g, truncate %d"
            % (theta, spec["factor"], spec["beta_fast"], spec["beta_slow"],
               spec["orig_ctx"], spec["attn_factor"], spec["truncate"]))


U32_KEYS = ("kind", "orig_ctx", "truncate")
F32_KEYS = ("factor", "low_freq", "high_freq", "beta_fast", "beta_slow",
            "attn_factor")


def same(a, b):
    """Whether two specs are the same band.

    The floats are compared at float32, because that is the width a .pnf
    param has and the width the engine builds from: K2-Horizon's
    attention_factor is 1.2772588722239782 in its config and 1.2772588729858
    once it has been through the file, and those are the same number as far
    as anything downstream can tell. Anything coarser than float32 would let
    a real difference through."""
    return (all(int(a[k]) == int(b[k]) for k in U32_KEYS)
            and all(np.float32(a[k]) == np.float32(b[k]) for k in F32_KEYS))
