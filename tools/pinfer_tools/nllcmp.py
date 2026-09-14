"""nllcmp: compare two `pinfer ppl --dump-nll` files, pairwise.

Reporting two perplexities and subtracting them is the wrong test: on a few
thousand tokens each estimate carries a standard error of several percent,
which is larger than the differences worth measuring. But the two models score
the *same* tokens and agree about which ones are hard, so the variance largely
cancels in the difference — about 4x tighter error bars. That is the number to
quote, with its t statistic; a claimed "no quality change" needs one.
"""
from __future__ import annotations

import math

import numpy as np


def run(a_path, b_path):
    a = np.loadtxt(a_path)
    b = np.loadtxt(b_path)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    d = b - a                       # positive = b has the higher loss = b is worse
    mean_d = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n))
    t = mean_d / se if se > 0 else 0.0
    print("positions      : %d" % n)
    print("mean nll  a    : %.4f nats   (ppl %.4f, %.4f bits/token)"
          % (a.mean(), math.exp(a.mean()), a.mean() / math.log(2.0)))
    print("mean nll  b    : %.4f nats   (ppl %.4f, %.4f bits/token)"
          % (b.mean(), math.exp(b.mean()), b.mean() / math.log(2.0)))
    print("difference     : %+.4f nats  (%+.2f%%)" % (mean_d, 100.0 * (math.exp(mean_d) - 1.0)))
    print("std error      : %.4f nats  (paired; unpaired would be %.4f)"
          % (se, float(a.std(ddof=1) / math.sqrt(n))))
    print("t              : %.2f" % t)
    print("verdict        : %s" % ("b is worse" if t > 2 else
                                   "a is worse" if t < -2 else "indistinguishable"))
    return 0
