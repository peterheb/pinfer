"""cardmeta: what a checkpoint says about itself, for the metadata table.

The engine never reads any of this — `pinfer info` and `pinfer -v` print it and
`pn_model_meta()` looks a key up — but a published `.pnf` that does not carry
its licence is a file nobody can safely redistribute, and one that does not say
which build of the converter wrote it is one whose numbers cannot be reproduced.

Beyond the licence the table answers "which bytes were these made from": the
repo, the file inside it, the commit it was downloaded at and its sha-256. Two
files that disagree on a benchmark are then a diff of two metadata tables
rather than an afternoon.

Nothing here guesses. A card with no `license:` line produces no `license` key
rather than a plausible one; `_name_or_path` becomes `source` only when it is
spelled the way a HuggingFace repo id is spelled, because a local directory
lands in that field just as often.
"""
from __future__ import annotations

import datetime
import glob
import hashlib
import os
import re
import string
import subprocess
import time

from . import gendefaults, pnf

# The order the keys go into the file, so that two conversions of the same
# checkpoint produce the same bytes: what the model is, where it came from,
# what may be done with it, and how this file was made. Anything else --meta
# names follows.
ORDER = ("family", "params", "source", "source_file", "revision", "source_sha256",
         "source_url", "card", "homepage",
         "license", "license_name", "license_link", "credit", "notice",
         "recipe", "imatrix", "converter", "converted", "pinfer_min")
# `imatrix` is the importance-matrix file a K-quant build from bf16 used; it is
# not derivable from the tensor table the way `recipe` is, so it rides here.

# Front-matter fields that name who made the model. HuggingFace has no standard
# one, so this is the short list of what cards actually use; a card with none of
# them gets no `credit` key.
CREDIT_KEYS = ("model_creator", "author", "organization", "developed_by")

# The same for the project behind the model. Only an absolute URL is taken: the
# field is also written as a repo id, a paper title and a sentence.
HOMEPAGE_KEYS = ("homepage", "repository", "project_page", "project_url")

# A GGUF's equivalents. `general.repo_url` is not in the ggml spec but several
# publishers write one; the rest are what converters emit around it.
GGUF_SOURCE_KEYS = ("general.repo_url", "general.source.url",
                    "general.source.repo_url",
                    "general.source.huggingface.repository")

# The oldest engine that can be given a file this converter writes. 0.2.0 is
# where the gen.* params arrived: an older build ignores the params it does not
# know and samples with its own defaults, which is a different model answering.
# 0.3.0 is the first release since, and the converter writes architectures
# and parameters 0.2.0 does not have (LFM2's experts, Ling 3.0, the think
# budget), so it vouches for nothing older (docs/RELEASING.md).
PINFER_MIN = "0.3.0"

# gendefaults tells families apart to choose sampling numbers; `family` is the
# same question answered with the name the vendor writes. A family whose card
# asks for nothing is absent from that table, so its name has to say.
FAMILY_NAMES = {"qwen3.5": "Qwen3.5", "qwen3.5-large": "Qwen3.5",
                "spark": "Spark-X2.5", "spark-x2.6": "Spark-X2.6",
                "granite4.2": "Granite 4",
                "smollm3": "SmolLM3", "minicpm5-1b": "MiniCPM5",
                "minicpm5-2b": "MiniCPM5", "lfm2": "LFM2",
                "lfm2.5": "LFM2.5", "lfm2.5-think": "LFM2.5", "lfm3": "LFM3",
                "lfm2.5-vl": "LFM2.5", "lfm2.5-vl-3b": "LFM2.5",
                # Xiaomi's distill is the 9B with more training: Qwen3.5's
                # family, its own vendor, template and license. The three OCR
                # SFTs of the 0.8B are Qwen3.5's family the same way.
                "mimo": "Qwen3.5", "lightonocr": "Qwen3.5",
                "xiaomi-ocr": "Qwen3.5", "ovisocr": "Qwen3.5",
                "gemma4": "Gemma 4", "ling3": "Ling",
                "nemotron-bolt": "Nemotron 3.5 Bolt",
                "k2-horizon": "K2-Horizon", "k2-horizon-0.9b": "K2-Horizon",
                "north": "North", "aion": "Aion"}

# Matched against the model name in order, so the longer prefix of a pair wins:
# every LFM2.5 name contains "lfm2", and Granite 4.0 is not in the table above.
NAME_FAMILIES = (("smollm3", "SmolLM3"), ("smollm2", "SmolLM2"),
                 ("minicpm5", "MiniCPM5"), ("qwen3.5", "Qwen3.5"),
                 ("spark-x2.6", "Spark-X2.6"), ("spark-x2.5", "Spark-X2.5"),
                 ("spark", "Spark-X2.5"),
                 ("lfm3", "LFM3"), ("lfm2.5", "LFM2.5"), ("lfm2", "LFM2"),
                 ("granite-4", "Granite 4"), ("granite4", "Granite 4"),
                 ("llama-3.2", "Llama 3.2"), ("llama3.2", "Llama 3.2"),
                 ("embeddinggemma", "EmbeddingGemma"),
                 ("qwen3-embedding", "Qwen3 Embedding"),
                 ("qwen3-reranker", "Qwen3 Embedding"), ("mmbert", "mmBERT"))

# Who made the model, by the HuggingFace org of its `source`, for a card whose
# front matter names nobody (most do not: Qwen's, Gemma's and Liquid's
# safetensors cards have no creator field). Without it a fresh conversion of
# Qwen3.5-4B wrote no `credit` while the shipped file, retagged with --meta
# credit=, had one. Each value is models.json's license.credit for every entry
# from that org. An org not listed gets no key, as before; a repack under
# somebody else's org (a third-party GGUF) is credited by --meta.
CREDITS = {"Qwen": "Alibaba Qwen", "google": "Google DeepMind",
           "LiquidAI": "Liquid AI", "ibm-granite": "IBM", "IFM": "MBZUAI IFM",
           "meta-llama": "Meta", "microsoft": "Microsoft Corporation",
           "nvidia": "NVIDIA", "openbmb": "OpenBMB", "CohereLabs": "Cohere Labs",
           "HuggingFaceTB": "Hugging Face", "XHToken": "XHToken",
           "XiaomiMiMo": "Xiaomi MiMo", "xiaomi-research": "xiaomi-research",
           "lightonai": "lightonai", "ATH-MaaS": "ATH-MaaS",
           "jhu-clsp": "Johns Hopkins University CLSP",
           "inclusionAI": "inclusionAI"}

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
        # "other" on its own says nothing; the name and the link are the license
        if name:
            out["license_name"] = name
        if link:
            out["license_link"] = link


def from_checkpoint(path, cfg=None):
    """Licence, credit, homepage and source from an HF checkpoint directory."""
    fm = front_matter(path)
    out = {}
    _licence(out, fm.get("license"), fm.get("license_name"), fm.get("license_link"))
    for k in CREDIT_KEYS:
        if fm.get(k):
            out["credit"] = fm[k]
            break
    for k in HOMEPAGE_KEYS:
        if fm.get(k, "").startswith("http"):
            out["homepage"] = fm[k]
            break
    repo = (cfg or {}).get("_name_or_path")
    if is_repo_id(repo):
        out["source"] = repo
    return out


def from_gguf(g):
    """The same from a GGUF's `general.*` keys."""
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


# --------------------------------------------------------- what came in ---

# What huggingface_hub leaves beside every file it fetched:
# <dir>/.cache/huggingface/download/<name>.metadata, whose first line is the
# commit the snapshot was taken at. Nothing else in a checkpoint records it.
_DL_CACHE = os.path.join(".cache", "huggingface", "download")
_SHA1 = re.compile(r"^[0-9a-f]{40}$")
_SHARD = re.compile(r"^(.+)-\d+-of-(\d+\.safetensors)$")


def _commit(fn):
    try:
        with open(fn, encoding="utf-8", errors="replace") as f:
            line = f.readline().strip()
    except OSError:
        return ""
    return line if _SHA1.match(line) else ""


def revision(path):
    """The HuggingFace commit `path` was downloaded at, or "".

    A snapshot's files each have their own .metadata and they agree, so the
    first that parses answers for the directory. A checkpoint that arrived some
    other way — a training output, a `cp -r` — has no download cache, and gets
    no key rather than an invented one.
    """
    if os.path.isdir(path):
        cands = sorted(glob.glob(os.path.join(path, _DL_CACHE, "*.metadata")))
    else:
        d, base = os.path.split(path)
        cands = [os.path.join(d, _DL_CACHE, base + ".metadata"), path + ".metadata"]
    for fn in cands:
        rev = _commit(fn)
        if rev:
            return rev
    return ""


def source_file(paths):
    """One name for the input: the GGUF's, the single safetensors', or the
    pattern the shards share — `model-*-of-00002.safetensors` says what the
    first shard's name alone does not. A file beside the shards that is not
    one of them (Nemotron 3.5 Bolt's model-frozen-shared-kv.safetensors)
    leaves no pattern to share, and the names are listed."""
    names = [os.path.basename(p) for p in paths]
    if len(names) == 1:
        return names[0]
    ms = [_SHARD.match(n) for n in names]
    if all(ms) and len({m.groups() for m in ms}) == 1:
        return "%s-*-of-%s" % ms[0].groups()
    return ",".join(names)


def sha256_of(paths, log=None):
    """sha256 of each file, comma-joined in the order given.

    This is a full read of the input — gigabytes — so the rate goes to the log:
    it is the disk that sets it, and on a board that is worth knowing.
    """
    out, nbytes = [], 0
    t0 = time.time()
    for fn in paths:
        h = hashlib.sha256()
        with open(fn, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
                nbytes += len(chunk)
        out.append(h.hexdigest())
    dt = time.time() - t0
    if log:
        log("  sha256 of the input: %.0f MB in %.1f s (%.0f MB/s)"
            % (nbytes / 1e6, dt, nbytes / 1e6 / max(dt, 1e-9)))
    return ",".join(out)


def from_input(path, files, log=None):
    """What the input itself contributes: its name, its digest, and the commit
    it was downloaded at.

    `files` is empty for a source with no weights beside its card — a directory
    stripped to its README and config — and then there is nothing to hash, so
    those two keys are simply not produced and whatever the file being retagged
    already says stands.
    """
    out = {}
    rev = revision(path)
    if rev:
        out["revision"] = rev
    if files:
        out["source_file"] = source_file(files)
        out["source_sha256"] = sha256_of(files, log)
    return out


# ------------------------------------------------- what came out of it ---

def family_name(arch, chat, name, shape=None):
    """The family as its vendor writes it, or "" when nothing recognises it.
    `shape` is the file's param table, as gendefaults.family takes it."""
    fam = FAMILY_NAMES.get(gendefaults.family(arch, chat, name, shape), "")
    if fam:
        return fam
    hint = (name or "").lower()
    for pat, disp in NAME_FAMILIES:
        if pat in hint:
            return disp
    return ""


def param_count(descs):
    """Parameters in a tensor table: every element of every tensor in it. A
    model with tied embeddings stores the matrix once and so counts it once,
    which is how its vendor counts it too. A padded vocabulary counts its
    padding, which is a few tenths of a percent and is what the file holds."""
    return sum(int(d.rows) * int(d.cols) for d in descs)


def human_params(n):
    """1235814400 -> "1.2B", 134515008 -> "135M": the size as a card writes it."""
    if n >= 1e9:
        return "%.1fB" % (n / 1e9)
    if n >= 1e6:
        return "%.0fM" % (n / 1e6)
    return "%.0fK" % (n / 1e3)


def recipe(weight_type, quant_source, types, encoder=False, headless=False):
    """The conversion that shaped the weights, as the command that would do it
    again. `types` is {tensor name: type} from the table, which is where the
    effective --lmhead and --embed are read off rather than from argv: `retag`
    has only the file, and both paths have to reconstruct the same line.

    A file repacked from a GGUF gets no types. They were the source's choices
    and not this converter's, and `--type q4_1` would misdescribe a file whose
    matrices came across as whatever they already were. The K-quant
    passthroughs are the exception and have to be written down: they are the
    flags that change what a GGUF repack produces (`q4_k` keeps Q4_K whole,
    `q6_k` keeps Q6_K too, `q4_0` keeps a Q4_0 source at 18 bytes a block
    rather than repacking it to q4_1's 20), and without them the recipe cannot
    tell a 665 MB file from a 718 MB one from a 772 MB one.

    An encoder (the `bidirectional` param, EmbeddingGemma 2) has no head at
    all, tied or not, so its embedding is only ever --embed; nor has a
    `headless` file, a decision model that reads its own head (K2-Type).
    """
    if quant_source == pnf.SRC_GGUF:
        if weight_type in (pnf.Q4_K, pnf.Q6_K, pnf.Q4_0):
            return "convert --type %s (GGUF repack)" % pnf.TYPE_NAMES[weight_type]
        return "convert (GGUF repack)"
    tn = pnf.TYPE_NAMES
    emb = types.get("embedding")
    head = None if encoder or headless else types.get("lm_head", emb)  # tied: the embedding is the lm_head
    out = "convert --type %s" % tn.get(weight_type, "?")
    if head is not None:
        # Always, because the default is a policy rather than --type: q4_1
        # everywhere leaves the output projection at q8_0.
        out += " --lmhead %s" % tn.get(head, "?")
    # --embed only where it is a separate matrix and not simply --type; a tied
    # embedding is the lm_head above and saying it twice would invite a file
    # whose two halves of one tensor disagree.
    if ("lm_head" in types or encoder or headless) and emb is not None and emb != weight_type:
        out += " --embed %s" % tn.get(emb, "?")
    # Gemma 4's per-layer token table, where it is not simply --type
    if types.get("ple_table", weight_type) != weight_type:
        out += " --ple %s" % tn.get(types["ple_table"], "?")
    # --promote: a class of per-layer matrix ("wv", "w_down") whose every
    # member is q8_0 in a q4_1 build. Read off the table like --lmhead, so a
    # retag reconstructs the same line the conversion printed.
    # A K build promotes to q6_k, and wv,w_down is its default, so only a list
    # that differs from that is written down (Gemma 4 E2B carries all but one
    # class at q6_k).
    if weight_type in (pnf.Q4_1, pnf.Q4_K):
        up = pnf.Q8_0 if weight_type == pnf.Q4_1 else pnf.Q6_K
        by_class = {}
        for k, t in types.items():
            if k.startswith("l") and "." in k and k.split(".", 1)[0][1:].isdigit():
                by_class.setdefault(k.rsplit(".", 1)[-1], set()).add(t)
        promoted = sorted(c for c, ts in by_class.items() if ts == {up})
        default = [] if weight_type == pnf.Q4_1 else ["w_down", "wv"]
        if promoted != default:
            out += " --promote %s" % (",".join(promoted) or "none")
    # A vision tower (v.*), read off its first block and its two ends. Only
    # where there is one: a text-only file's line is what it always was.
    # LFM3-VL's tower is convolutional and has no v.l0.q; its first block's
    # w_up is the same --vision-type (d1-2B's line lacked the flag without it).
    vt = types.get("v.l0.q", types.get("v.l0.w_up"))
    if vt is not None:
        out += " --vision-type %s" % tn.get(vt, "?")
        merger = "v.merge_fc1" if "v.merge_fc1" in types else "v.proj"    # Qwen3.5's, Gemma 4's
        for flag, key in (("patch", "v.patch"), ("merger", merger)):
            if types.get(key, vt) != vt:
                out += " --vision-%s-type %s" % (flag, tn.get(types[key], "?"))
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
    the keys that follow from it, then this converter's own stamp, then --meta
    on top, which wins — the user gave it precisely because the card was wrong
    or absent."""
    auto = dict(auto or {})
    if source:
        auto["source"] = source
    user = dict(user or {})

    def settled(k):
        """What a key will end up as. The derived keys below follow --meta, so
        that correcting `source` by hand moves the links with it."""
        return user.get(k, auto.get(k, ""))

    repo = settled("source")
    if is_repo_id(repo):
        auto["card"] = _HF_PREFIX + repo            # the card is the repo page
        if not auto.get("credit") and repo.split("/")[0] in CREDITS:
            auto["credit"] = CREDITS[repo.split("/")[0]]
        rev, fn = settled("revision"), settled("source_file")
        # A shard pattern or a list names no single blob, so a sharded checkpoint points
        # at the repo rather than at a URL that would 404.
        deep = rev and fn and "*" not in fn and "," not in fn
        auto["source_url"] = _HF_PREFIX + repo + \
            ("/blob/%s/%s" % (rev, fn) if deep else "")
    if settled("license").lower().startswith("llama3"):
        # The Llama 3 community license requires this string on anything built
        # with the model. No other license in use here asks for wording.
        auto["notice"] = "Built with Llama"
    auto["converter"] = converter_stamp()
    auto["converted"] = datetime.date.today().isoformat()
    auto["pinfer_min"] = PINFER_MIN
    out = {}
    for k in ORDER:
        v = user.pop(k, auto.get(k))
        if v:
            out[k] = v
    out.update(user)
    return out
