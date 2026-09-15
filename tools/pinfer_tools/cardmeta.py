"""cardmeta: what a checkpoint says about itself, for the metadata table.

The engine never reads any of this — `pinfer info` and `pinfer -v` print it and
`pn_model_meta()` looks a key up — but a published `.pnf` that does not carry
its licence is a file nobody can safely redistribute, and one that does not say
which build of the converter wrote it is one whose numbers cannot be reproduced.

Nothing here guesses. A card with no `license:` line produces no `license` key
rather than a plausible one; `_name_or_path` becomes `source` only when it is
spelled the way a HuggingFace repo id is spelled, because a local directory
lands in that field just as often.
"""
from __future__ import annotations

import datetime
import os
import string
import subprocess

# The order the keys go into the file, so that two conversions of the same
# checkpoint produce the same bytes. Anything else --meta names follows.
ORDER = ("license", "license_name", "license_link", "credit", "source",
         "converter", "converted")

# Front-matter fields that name who made the model. HuggingFace has no standard
# one, so this is the short list of what cards actually use; a card with none of
# them gets no `credit` key.
CREDIT_KEYS = ("model_creator", "author", "organization", "developed_by")

# A GGUF's equivalents. `general.repo_url` is not in the ggml spec but several
# publishers write one; the rest are what converters emit around it.
GGUF_SOURCE_KEYS = ("general.repo_url", "general.source.url",
                    "general.source.repo_url",
                    "general.source.huggingface.repository")

_HF_PREFIX = "https://huggingface.co/"
_ID_CHARS = set(string.ascii_letters + string.digits + "._-")


def is_repo_id(s):
    """`org/name`, the way a HuggingFace repo is spelled. Deliberately narrow:
    a local checkpoint path also lands in the fields this is asked about."""
    if not isinstance(s, str) or s != s.strip() or s.count("/") != 1:
        return False
    org, name = s.split("/")
    return bool(org) and bool(name) and not org.startswith(".") and \
        set(org) <= _ID_CHARS and set(name) <= _ID_CHARS


def front_matter(path):
    """The scalar fields of a model card's YAML front matter.

    Not a YAML parser. Every field wanted here is `key: value` on one line at
    column zero, and a card that writes one as a block or a list is one this
    reads nothing from rather than one it guesses at.
    """
    fn = os.path.join(path, "README.md")
    if not os.path.exists(fn):
        return {}
    out = {}
    with open(fn, encoding="utf-8", errors="replace") as f:
        if f.readline().strip() != "---":
            return {}
        for line in f:
            if line.strip() == "---":
                break
            if not line[:1].strip() or ":" not in line:
                continue            # indented, so part of a list or a mapping
            k, _, v = line.partition(":")
            v = v.strip().strip("\"'")
            if v and v[0] not in "[{|>&*":
                out[k.strip()] = v
    return out


def _licence(out, lic, name, link):
    if not lic:
        return
    out["license"] = lic
    if lic.lower() == "other":
        # "other" on its own says nothing; the name and the link are the licence
        if name:
            out["license_name"] = name
        if link:
            out["license_link"] = link


def from_checkpoint(path, cfg=None):
    """Licence, credit and source from an HF checkpoint directory."""
    fm = front_matter(path)
    out = {}
    _licence(out, fm.get("license"), fm.get("license_name"), fm.get("license_link"))
    for k in CREDIT_KEYS:
        if fm.get(k):
            out["credit"] = fm[k]
            break
    repo = (cfg or {}).get("_name_or_path")
    if is_repo_id(repo):
        out["source"] = repo
    return out


def from_gguf(g):
    """The same three from a GGUF's `general.*` keys."""
    out = {}
    _licence(out, g.str("general.license", ""), g.str("general.license.name", ""),
             g.str("general.license.link", ""))
    for k in ("general.organization", "general.author"):
        v = g.str(k, "")
        if v:
            out["credit"] = v
            break
    for k in GGUF_SOURCE_KEYS:
        v = g.str(k, "")
        if v.startswith(_HF_PREFIX):
            v = v[len(_HF_PREFIX):].strip("/")
        if is_repo_id(v):
            out["source"] = v
            break
    return out


def _git_sha():
    """The short sha of the tree this file is in, or "" when it is not in one
    (an installed copy, a tarball)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        r = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.decode("ascii", "replace").strip() if r.returncode == 0 else ""


def converter_stamp():
    from . import __version__
    sha = _git_sha()
    return "pinfer-tools %s%s" % (__version__, " " + sha if sha else "")


def merge(auto, user=None, source=None):
    """The table as it goes into the file: what the source said about itself,
    then this converter's own stamp, then --meta on top, which wins — the user
    gave it precisely because the card was wrong or absent."""
    auto = dict(auto or {})
    if source:
        auto["source"] = source
    auto["converter"] = converter_stamp()
    auto["converted"] = datetime.date.today().isoformat()
    user = dict(user or {})
    out = {}
    for k in ORDER:
        v = user.pop(k, auto.get(k))
        if v:
            out[k] = v
    out.update(user)
    return out
