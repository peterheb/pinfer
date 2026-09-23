"""An optional GPU for the two slow steps of a build, and nothing else.

pinfer-tools needs numpy and only numpy. When PyTorch with CUDA happens to be
installed, two things can use it instead:

  * the K-quant scale search (kquant.py), which is independent per 256-weight
    super-block and so is exactly the shape of work a GPU is for. The torch
    path must write the same bytes as the numpy one: same float32 operations
    in the same order, so the choice of device is invisible in the file.
  * the reference forward's matmuls (ref_llama.linear), which is what
    `pinfer-tools imatrix` spends its time in. They stay float64 on the card,
    so the importance matrix is the same statistic to rounding.

Nothing is imported until one of those asks, and every "no" falls back to
numpy: no torch, a torch without CUDA, or `--device cpu`. Only an explicit
`--device cuda` that cannot be honoured is an error, because the person asked
for it and would otherwise wait an hour without knowing why.

The choice: `--device` on the commands that take it, else the PINFER_DEVICE
environment variable, else "auto".
"""
from __future__ import annotations

import os
import sys

CHOICES = ("auto", "cpu", "cuda")

_pref = None          # what was asked for
_dev = False          # False = not resolved yet; None = numpy; else a torch.device
_said = False


def configure(pref=None):
    """Set the preference: an argument wins over PINFER_DEVICE, which wins
    over auto. Resolution is lazy, so a command that never reaches an
    accelerated step never imports torch."""
    global _pref, _dev
    p = (pref or os.environ.get("PINFER_DEVICE") or "auto").strip().lower()
    if p not in CHOICES:
        raise SystemExit("--device %r: expected one of %s" % (p, ", ".join(CHOICES)))
    _pref, _dev = p, False


def device():
    """The torch.device to run on, or None for numpy."""
    global _dev
    if _dev is not False:
        return _dev
    if _pref is None:
        configure()
    _dev = None
    if _pref == "cpu":
        return None
    try:
        import torch
    except ImportError:
        if _pref == "cuda":
            raise SystemExit("--device cuda: PyTorch is not installed "
                             "(pip install torch; the numpy path needs nothing)")
        return None
    if not torch.cuda.is_available():
        if _pref == "cuda":
            raise SystemExit("--device cuda: this PyTorch sees no CUDA device")
        return None
    _dev = torch.device("cuda")
    return _dev


def say(what):
    """One line on stderr the first time an accelerated step runs, so a log
    says which device produced it."""
    global _said
    d = device()
    if d is None or _said:
        return
    import torch
    _said = True
    sys.stderr.write("  %s on %s (torch %s)\n"
                     % (what, torch.cuda.get_device_name(d), torch.__version__))
