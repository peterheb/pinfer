#!/usr/bin/env python3
"""The sampler's reference table: what transformers makes of a logit vector,
a history and a model card's settings, for tests/samplecheck.c.

    venv/bin/python -I tests/sampleref.py > tests/sample/golden.txt

Each case runs transformers' own processors in the order generate() builds
them (generation/utils.py, _get_logits_processor): the repetition penalty
over the history, then temperature, top_k, top_p and min_p, each only where
generate() would add it. transformers has no presence penalty, so the one
here is vLLM's (model_executor/layers/utils.py, apply_penalties): a flat
subtraction from every id the output holds, after the repetition penalty
and before the temperature. A case's prompt is what the context holds before
the answer and its history the answer so far: transformers' repetition
penalty counts both (they are its input_ids), and vLLM's presence penalty
only the answer. A temperature of 0 is generate()'s greedy search, where the
penalties run and no warper does.

The answer is the distribution a draw is taken from: every id left with a
probability above zero, and that probability, from torch's float32 softmax.
Two places where transformers' answer turns on something other than the
settings are kept out, and a case that strays into one is refused: a tie at
the k-th logit, where TopKLogitsWarper keeps every tied id and pinfer the
lower ones, and a top_p or min_p boundary within 1e-4 of a candidate, where
the order a float sum is taken in decides.

The file is a line a field, a case at a time:

    case <what it is for>
    cfg <temperature> <top_p> <top_k> <min_p> <repetition> <presence>
    logits <V> <value or value*count> ...
    prompt <id> ...
    hist <id> ...
    want <n> <id:p or first-last:p> ...
"""
import sys

import numpy as np
import torch
import transformers
from transformers.generation.logits_process import (
    MinPLogitsWarper, RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper,
    TopKLogitsWarper, TopPLogitsWarper)

MARGIN = 1e-4


def reference(logits, prompt, hist, temp, top_p, top_k, min_p, repeat, presence):
    """-> (ids, probabilities), ids ascending, every probability above 0."""
    scores = torch.tensor(np.asarray(logits, dtype=np.float32)).unsqueeze(0)
    ids = torch.tensor([list(prompt) + list(hist)], dtype=torch.long)
    if repeat != 1.0 and ids.shape[1]:
        scores = RepetitionPenaltyLogitsProcessor(penalty=repeat)(ids, scores)
    if presence != 0.0 and hist:
        seen = torch.zeros_like(scores, dtype=torch.bool)
        seen[0, sorted(set(hist))] = True
        scores = scores - presence * seen
    if temp <= 0.0:
        return [int(scores.argmax())], [1.0]
    if temp != 1.0:
        scores = TemperatureLogitsWarper(temp)(ids, scores)
    if top_k:
        v = torch.sort(scores[0], descending=True).values
        if top_k < len(v) and v[top_k - 1] == v[top_k] and torch.isfinite(v[top_k]):
            raise SystemExit("a tie at the %d-th logit" % top_k)
        scores = TopKLogitsWarper(top_k=top_k)(ids, scores)
    if top_p < 1.0:
        q = np.sort(torch.softmax(scores[0].double(), -1).numpy())[::-1]
        cum = np.cumsum(q)
        n = int(np.argmax(cum >= top_p)) + 1          # the nucleus: n most likely
        lo = cum[n - 2] if n > 1 else 0.0
        if top_p - lo < MARGIN or cum[n - 1] - top_p < MARGIN or (n < len(q) and q[n - 1] == q[n]):
            raise SystemExit("top_p %g lands within %g of a candidate" % (top_p, MARGIN))
        scores = TopPLogitsWarper(top_p=top_p)(ids, scores)
    if min_p > 0.0:
        q = torch.softmax(scores[0].double(), -1).numpy()
        r = q[q > 0] / q.max()
        if np.any(np.abs(r - min_p) < MARGIN):
            raise SystemExit("min_p %g lands within %g of a candidate" % (min_p, MARGIN))
        scores = MinPLogitsWarper(min_p=min_p)(ids, scores)
    p = torch.softmax(scores[0], -1).numpy()
    keep = np.nonzero(p > 0)[0]
    return [int(i) for i in keep], [float(p[i]) for i in keep]


def f32(x):
    """A float32 in as few digits as read back to the same bits."""
    x = float(np.float32(x))
    if np.isinf(x):
        return "-inf" if x < 0 else "inf"
    for d in range(6, 10):
        s = "%.*g" % (d, x)
        if np.float32(float(s)) == np.float32(x):
            return s
    return "%.9g" % x


def runs(vals):
    out, i = [], 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        out.append(f32(vals[i]) if i == j else "%s*%d" % (f32(vals[i]), j - i + 1))
        i = j + 1
    return out


def ranges(ids, ps):
    out, i = [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1 and ps[j + 1] == ps[i]:
            j += 1
        at = "%d" % ids[i] if i == j else "%d-%d" % (ids[i], ids[j])
        out.append("%s:%s" % (at, f32(ps[i])))
        i = j + 1
    return out


def blocks(*spec):
    """(value, count) pairs, written out."""
    return np.concatenate([np.full(n, v, np.float32) for v, n in spec])


def normal(V, sd, seed):
    return (np.random.default_rng(seed).standard_normal(V) * sd).astype(np.float32)


def case(what, logits, hist=(), temp=1.0, top_p=1.0, top_k=0, min_p=0.0, repeat=1.0,
         presence=0.0, prompt=()):
    logits = np.asarray(logits, dtype=np.float32)
    ids, ps = reference(logits, prompt, hist, temp, top_p, top_k, min_p, repeat, presence)
    print("case %s" % what)
    print("cfg %s %s %d %s %s %s" % (f32(temp), f32(top_p), top_k, f32(min_p), f32(repeat),
                                     f32(presence)))
    print("logits %d %s" % (len(logits), " ".join(runs(list(logits)))))
    print("prompt %s" % " ".join(str(t) for t in prompt))
    print("hist %s" % " ".join(str(t) for t in hist))
    print("want %d %s" % (len(ids), " ".join(ranges(ids, ps))))


def top_mass(logits, k, temp=1.0, hist=(), presence=0.0):
    """The share of the mass the k most likely hold, after the presence
    penalty and the temperature, for a case's name."""
    x = torch.tensor(logits).double()
    if hist:
        x[sorted(set(hist))] -= presence
    q = np.sort(torch.softmax(x / temp, -1).numpy())[::-1]
    return q[:k].sum()


def main():
    print("# tests/sampleref.py: transformers %s, torch %s, numpy %s"
          % (transformers.__version__, torch.__version__, np.__version__))

    # The penalty, through the probabilities it leaves: id 0 is in the
    # history three times and id 1 once, and each moves once.
    case("repetition 2 on both signs, an id seen three times and one seen once",
         [3.0, -2.0, 1.5, -0.5, 4.0, -6.0, 0.75, -1.25], hist=(0, 1, 0, 0), repeat=2.0)

    # What each penalty counts: the repetition penalty the prompt and the
    # answer, every id once however far back, and the presence penalty the
    # answer alone.
    small = [0.5, 1.0, 2.0, -1.0, 0.0, 3.0, 2.9, -2.0, 1.5, 2.85, 0.0, 0.2,
             -0.5, 2.0, 1.0, 0.1]
    case("repetition 1.3 over the prompt and the answer, presence 0.5 over the answer",
         small, prompt=(2, 5, 5, 9, 12, 3), hist=(5, 7, 7), repeat=1.3, presence=0.5)
    case("a prompt and no answer yet: repetition 1.2 moves the prompt's ids, presence 1 none",
         small, prompt=(5, 6, 9, 13), repeat=1.2, presence=1.0)
    lg = normal(512, 1.5, 8)
    best = int(np.argmax(lg))
    rest = [int(i) for i in np.argsort(lg)[:40]]
    case("no window: the best id, 400 tokens back, still moves at repetition 1.5",
         lg, hist=tuple([best] + [rest[i % 40] for i in range(399)]), top_k=40, repeat=1.5)

    # Cards as they ship (README, the sampling table), on vocabularies of
    # random logits with a history among the likely ids.
    lg = normal(512, 1.0, 1)
    top = [int(i) for i in np.argsort(-lg)[:40]]
    hist = tuple(top[::3] + top[1:6] + top[:4])
    case("LFM3's card: temperature 0.1, top_k 50, repetition 1.1", lg, hist=hist,
         temp=0.1, top_k=50, repeat=1.1)

    lg = normal(512, 2.5, 2)
    top = [int(i) for i in np.argsort(-lg)[:30]]
    hist = tuple(top[::2] + top[:3])
    case("Qwen3.5's thinking card: temperature 1, top_p 0.95, top_k 20, presence 1.5; "
         "the 20 hold %.2f of the mass" % top_mass(lg, 20, 1.0, hist, 1.5),
         lg, hist=hist, top_p=0.95, top_k=20, presence=1.5)

    lg = np.concatenate([4.0 - 0.03 * np.arange(64, dtype=np.float32),
                         normal(936, 0.5, 3)]).astype(np.float32)
    case("Gemma 4's card: temperature 1, top_p 0.95, top_k 64; the 64 hold %.2f of the mass"
         % top_mass(lg, 64), lg, top_p=0.95, top_k=64)

    lg = normal(512, 3.0, 4)
    hist = tuple(int(i) for i in np.argsort(-lg)[:6])
    case("North's card: temperature 0.7, top_p 0.8, top_k 20, presence 1.5; the 20 hold "
         "%.3f of the mass, and the nucleus is 0.8 of that" % top_mass(lg, 20, 0.7, hist, 1.5),
         lg, hist=hist, temp=0.7, top_p=0.8, top_k=20, presence=1.5)

    lg = normal(512, 1.0, 5)
    case("LFM2.5-VL's card: temperature 0.1, min_p 0.15, repetition 1.05", lg,
         hist=tuple(int(i) for i in np.argsort(-lg)[:5]), temp=0.1, min_p=0.15, repeat=1.05)

    lg = normal(512, 1.5, 6)
    case("min_p 0.1 after top_p 0.9", lg, top_p=0.9, min_p=0.1)

    lg = normal(512, 1.5, 7)
    case("temperature 0.7 and no cut: the softmax itself", lg, temp=0.7)

    # Past the 1024 most likely, where the search starts. Blocks of equal
    # logits keep the file short; the nucleus ends where a block does.
    flat = blocks((0.0, 250), (-0.1, 250), (-0.2, 250), (-0.3, 250), (-0.4, 250), (-0.5, 250))
    q = np.sort(torch.softmax(torch.tensor(flat).double(), -1).numpy())[::-1]
    p = float(np.float32(q[:1250].sum() - q[1249] / 2))
    case("top_p %s alone, the nucleus 1250 of 1500 ids" % f32(p), flat, top_p=p)
    case("temperature 1 and no cut over 1500 ids: every one a candidate", flat)
    case("min_p 0.5 alone, its floor past the 1024 most likely",
         blocks((0.0, 250), (-0.1, 250), (-0.2, 250), (-0.3, 250), (-0.4, 250), (-1.0, 250)),
         min_p=0.5)

    # Masked ids, as JSON mode and a tool call's grammar write them.
    lg = np.full(64, -np.inf, np.float32)
    lg[[3, 9, 17, 40, 41]] = [1.0, 2.5, -1.0, 0.5, 2.0]
    case("five ids left by a mask, top_k 20: the masked never candidates", lg, top_k=20)
    lg = flat.copy()
    lg[::7] = -np.inf
    case("a mask over 1500 ids and no cut", lg)

    # Greedy: the penalties run, then the largest logit, the lower id on a tie.
    lg = np.array([0.5, 1.0, 2.0, -1.0, 0.0, 3.0, 2.9, -2.0, 1.5, 2.85, 0.0, 0.2,
                   -0.5, 2.0, 1.0, 0.1], np.float32)
    case("greedy, repetition 1.3 on the two best: the third wins", lg, hist=(5, 5, 6),
         temp=0.0, repeat=1.3)
    case("greedy, presence 0.2 on the best: the second wins", lg, hist=(5,), temp=0.0,
         presence=0.2)
    case("greedy: a tie goes to the lower id", [0.0, 1.0, 3.0, 2.0, 3.0, 1.0], temp=0.0)


if __name__ == "__main__":
    sys.exit(main())
