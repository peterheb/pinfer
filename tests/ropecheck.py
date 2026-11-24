#!/usr/bin/env python3
"""pinfer_tools.rope against HuggingFace transformers, frequency by frequency.

    python3 tests/ropecheck.py [dl/Llama-3.2-1B-Instruct ...]

`rope.py` is written from the definition so that it is able to disagree with
the engine. That only helps if it is itself right, and the way to know is to
compare it against the implementation the checkpoints were produced with -
`transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS` - on the configs this
repository actually converts, plus a sweep of synthetic ones that walk the
band boundaries where an off-by-one in the ramp would hide.

On tolerance. transformers computes the whole band in float32; rope.py and
the engine compute it in double, for the reason core/forward.c gives. So the
two cannot be compared with one number, and the comparison is split the way
the band itself is:

  * the dimensions left alone, and the dimensions divided by `factor`
    outright, must agree to a couple of float32 ulps - there is no arithmetic
    there beyond one divide;
  * *which* dimensions those are must match exactly, which is what catches a
    boundary off by one, low and high swapped, or a ramp running backwards;
  * inside the ramp the two mix values a factor of up to 40 apart after
    dividing by a width that can be well under one index, so float32 loses
    tens of ulps there. Those get 1e-5 relative, which is still five orders
    of magnitude tighter than any real mistake: a missing divide moves a
    frequency by `factor`, and moving the boundary by one index moves it by
    the ramp's whole step.

Skipped with a message if transformers or torch is missing: this is the only
check in the tree that needs either for a *number* rather than a tokenizer.
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from pinfer_tools import rope                                    # noqa: E402

BAD = 0
QUIET = 0


def fail(msg):
    global BAD
    BAD += 1
    print("  FAIL %s" % msg)


def hf_inv_freq(path, layer_type=None):
    """What transformers builds for the checkpoint at `path`, and its
    attention multiplier; for one layer type's nest where the config keeps
    one per type (Aion). Loaded through `AutoConfig.from_pretrained` so that
    the legacy `rope_scaling` spelling and the out-of-nest
    `original_max_position_embeddings` go through transformers' own
    normalisation rather than this file's idea of it."""
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    # trust_remote_code because K2-Horizon ships its own config class. The
    # directories checked here are ones the operator already downloaded and
    # is about to convert; nothing is fetched.
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    if layer_type is not None:
        n = cfg.rope_parameters[layer_type]
        rtype = n.get("rope_type", "default")
        if rtype == "default":
            return rope.base_inv_freq(n["rope_theta"], hd), 1.0, hd
        inv, attn = ROPE_INIT_FUNCTIONS[rtype](cfg, device="cpu", layer_type=layer_type)
        return inv.numpy().astype(np.float64), float(attn), hd
    try:
        cfg.standardize_rope_params()
        rtype = cfg.rope_parameters.get("rope_type", "default")
    except AttributeError:
        # a config class that never declared rope_parameters at all, which
        # only happens when there is no scaling to declare
        rtype = "default"
    if rtype == "default":
        theta = getattr(cfg, "rope_parameters", {}).get(
            "rope_theta", getattr(cfg, "rope_theta", 10000.0))
        return rope.base_inv_freq(theta, hd), 1.0, hd
    inv, attn = ROPE_INIT_FUNCTIONS[rtype](cfg, device="cpu")
    return inv.numpy().astype(np.float64), float(attn), hd


def regions(f, base, factor):
    """Which frequencies were left alone and which were divided by `factor`
    outright. Both scalings leave a run of each at the two ends of the band
    with a ramp between, and where the two changes of regime fall is the part
    of the answer a transcription error moves."""
    close = lambda a, b: np.abs(a - b) <= 8.0 * np.finfo(np.float32).eps * np.abs(b)
    kept = close(f, base)
    scaled = close(f, base / factor) & ~kept
    return {"kept": kept, "scaled": scaled}


def compare(label, cfg_dict, path, verbose=True, layer_type=None, spec=None, theta=None):
    """`layer_type`, `spec` and `theta`: one layer type of a config that
    keeps a nest per type, with the band the converter read for it."""
    global QUIET
    try:
        want, want_attn, dim = hf_inv_freq(path, layer_type)
    except Exception as e:                       # a config transformers rejects
        print("  skip %s: transformers says %s" % (label, e))
        return
    if spec is None:
        spec = rope.spec_from_config(cfg_dict, label)
        theta = rope.theta_of(cfg_dict)
    got = rope.inv_freq(spec, theta, dim)
    if got.shape != want.shape:
        return fail("%s: %d frequencies, transformers built %d"
                    % (label, got.shape[0], want.shape[0]))

    base = rope.base_inv_freq(theta, dim)
    factor = spec["factor"] if spec["kind"] != rope.NONE else 1.0
    mine = regions(got, base, factor)
    theirs = regions(want, base, factor)
    for r in ("kept", "scaled"):
        if not np.array_equal(mine[r], theirs[r]):
            bad = np.nonzero(mine[r] != theirs[r])[0]
            return fail("%s: dimensions %s land in the %r region here and not "
                        "in transformers (or the other way round)"
                        % (label, list(bad[:8]), r))
    rel = np.abs(got - want) / np.maximum(np.abs(want), 1e-300)
    ramp = ~(mine["kept"] | mine["scaled"])
    tol = np.where(ramp, 1e-5, 4.0 * np.finfo(np.float32).eps)
    if (rel > tol).any():
        i = int(np.argmax(rel / tol))
        return fail("%s: inv_freq[%d] = %.17g, transformers %.17g, relative "
                    "%.3g against %.3g (%s)"
                    % (label, i, got[i], want[i], rel[i], tol[i],
                       "inside the ramp" if ramp[i] else "outside the ramp"))
    if abs(spec["attn_factor"] - want_attn) > 1e-12:
        return fail("%s: attention_factor %.17g, transformers says %.17g"
                    % (label, spec["attn_factor"], want_attn))
    moved = np.abs(got - base) / base
    if verbose:
        print("  ok   %-36s %-7s %2d kept / %2d ramp / %2d scaled of %d, "
              "worst %.1f%%, attn %.6g"
              % (label, rope.KIND_NAME[spec["kind"]], mine["kept"].sum(),
                 int((~(mine["kept"] | mine["scaled"])).sum()),
                 mine["scaled"].sum(), len(base), 100.0 * moved.max(),
                 spec["attn_factor"]))
    else:
        QUIET += 1


def synthetic():
    """Configs that put the band boundary where an off-by-one would show.

    llama3: sweep `factor` and the two freq factors so a boundary lands on,
    just inside and just outside a dimension index, and so the ramp is wide
    (1/32) and narrow (2/2.5). yarn: sweep beta_fast, beta_slow, theta and
    `truncate` so the correction range lands on an integer, below zero, above
    dim - 1, and collapsed to a single point."""
    out = []
    for hd in (64, 128):
        for theta in (10000.0, 500000.0, 1e6, 1e7):
            for factor in (2.0, 8.0, 32.0):
                for lo, hi in ((1.0, 4.0), (1.0, 32.0), (4.0, 8.0), (2.0, 2.5)):
                    out.append(("llama3 hd%d th%g f%g %g/%g"
                                % (hd, theta, factor, lo, hi),
                                dict(model_type="llama",
                                     hidden_size=hd * 8, num_attention_heads=8,
                                     num_key_value_heads=8,
                                     head_dim=hd, num_hidden_layers=1,
                                     intermediate_size=hd, vocab_size=32,
                                     max_position_embeddings=131072,
                                     rope_theta=theta,
                                     rope_scaling=dict(
                                         rope_type="llama3", factor=factor,
                                         low_freq_factor=lo, high_freq_factor=hi,
                                         original_max_position_embeddings=8192))))
            for factor in (4.0, 16.0, 40.0):
                for bf, bs in ((32.0, 1.0), (128.0, 4.0), (8.0, 1.0),
                               (1024.0, 512.0), (2.0, 1.0)):
                    for trunc in (True, False):
                        out.append(("yarn hd%d th%g f%g b%g/%g t%d"
                                    % (hd, theta, factor, bf, bs, trunc),
                                    dict(model_type="llama",
                                         hidden_size=hd * 8, num_attention_heads=8,
                                         num_key_value_heads=8,
                                         head_dim=hd, num_hidden_layers=1,
                                         intermediate_size=hd, vocab_size=32,
                                         max_position_embeddings=131072,
                                         rope_theta=theta,
                                         rope_scaling=dict(
                                             rope_type="yarn", factor=factor,
                                             beta_fast=bf, beta_slow=bs,
                                             truncate=trunc,
                                             original_max_position_embeddings=8192))))
    for factor in (1.0, 2.0, 8.0):
        out.append(("linear f%g" % factor,
                    dict(model_type="llama", hidden_size=512,
                         num_attention_heads=8, num_key_value_heads=8, head_dim=64,
                         num_hidden_layers=1, intermediate_size=64, vocab_size=32,
                         max_position_embeddings=8192, rope_theta=10000.0,
                         rope_scaling=dict(rope_type="linear", factor=factor))))
    out.append(("default", dict(model_type="llama", hidden_size=512,
                                num_attention_heads=8, num_key_value_heads=8,
                                head_dim=64, num_hidden_layers=1,
                                intermediate_size=64, vocab_size=32,
                                max_position_embeddings=8192, rope_theta=10000.0)))
    return out


def refuses():
    """Types and combinations the converter must keep refusing, so that
    widening the guard for llama3 and yarn did not widen it for longrope."""
    return [
        ("longrope", dict(rope_type="longrope", factor=8.0,
                          short_factor=[1.0] * 32, long_factor=[2.0] * 32,
                          original_max_position_embeddings=4096)),
        ("dynamic", dict(rope_type="dynamic", factor=8.0)),
        ("yarn+mscale", dict(rope_type="yarn", factor=16.0, mscale=1.0,
                             mscale_all_dim=0.0,
                             original_max_position_embeddings=8192)),
        ("yarn partial", dict(rope_type="yarn", factor=16.0,
                              partial_rotary_factor=0.5,
                              original_max_position_embeddings=8192)),
        ("llama3 no low", dict(rope_type="llama3", factor=32.0,
                               high_freq_factor=4.0,
                               original_max_position_embeddings=8192)),
        ("llama3 hi<=lo", dict(rope_type="llama3", factor=32.0,
                               low_freq_factor=4.0, high_freq_factor=1.0,
                               original_max_position_embeddings=8192)),
        ("made up", dict(rope_type="parabolic", factor=2.0)),
    ]


def main(argv):
    global QUIET
    try:
        import transformers, torch                               # noqa: F401
    except ImportError as e:
        print("ropecheck: no %s - skipping" % e.name)
        return 0
    print("== checkpoints")
    if not argv:
        print("  (none given; pass checkpoint directories to check real configs)")
    for d in argv:
        p = os.path.join(d, "config.json")
        if not os.path.exists(p):
            print("  skip %s: no config.json" % d)
            continue
        cfg = json.load(open(p))
        label = os.path.basename(os.path.abspath(d))
        # A llama-arch config with sliding layers keeps one nest per layer
        # type, which rope.nest reads as no rope at all; each type is checked
        # as the converter reads it (convert.llama_layer_kinds): the full
        # layers' band, and the sliding layers' plain one
        try:
            from pinfer_tools import convert
            lk = (convert.llama_layer_kinds(cfg, int(cfg.get("num_hidden_layers", 0)), p)
                  if convert.detect_arch(cfg) == "llama" else None)
        except SystemExit as e:
            print("  skip %s: %s" % (label, str(e).split("\n")[0]))
            continue
        if lk:
            compare(label + " full", cfg, d, layer_type="full_attention",
                    spec=lk["spec"], theta=lk["theta"])
            compare(label + " sliding", cfg, d, layer_type="sliding_attention",
                    spec=rope.spec_from_config({}), theta=lk["theta_sliding"])
            continue
        try:
            compare(label, cfg, d)
        except rope.Unsupported as e:
            print("  skip %s: %s" % (os.path.basename(d), str(e).split("\n")[0]))

    cases = synthetic()
    print("== synthetic (%d)" % len(cases))
    tmp = tempfile.mkdtemp(prefix="ropecheck.")
    try:
        for label, cfg in cases:
            with open(os.path.join(tmp, "config.json"), "w") as fh:
                json.dump(cfg, fh)
            compare(label, cfg, tmp, verbose=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  %d of %d agree with transformers" % (QUIET, len(cases)))

    print("== refused")
    for label, nest in refuses():
        cfg = dict(model_type="llama", hidden_size=512, num_attention_heads=8,
                   head_dim=64, num_hidden_layers=1,
                   max_position_embeddings=131072, rope_theta=10000.0,
                   rope_scaling=nest)
        try:
            rope.spec_from_config(cfg, label)
        except rope.Unsupported as e:
            print("  ok   %-14s refused: %s" % (label, str(e).split("\n")[0]))
        else:
            fail("%s: accepted, and the engine cannot build it" % label)

    print("ropecheck: %s" % ("FAILED (%d)" % BAD if BAD else "ok"))
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
