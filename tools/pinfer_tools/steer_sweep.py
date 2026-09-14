"""steer-sweep: one steering vector, every layer, several scales, one CSV.

    pinfer-tools steer-sweep model.pnf --server http://127.0.0.1:8111 \\
        --pairs docs/steering/concise_pairs.json \\
        --prompts docs/steering/heldout_prompts.json \\
        --probes docs/steering/factual_probes.json \\
        --neutral docs/steering/neutral.txt \\
        --scales 0.05,0.1,0.2,0.4 --vec-dir out/vec --out out/sweep.csv

The question a sweep answers is not "does the vector work" but "where in the
stack, and at what price". So every cell reports a gain and two costs, and the
CSV is meant to be read as a trade-off rather than a leaderboard:

  gain    mean answer length in tokens, and the fraction of answers that ran
          into --max-tokens rather than stopping.
  cost 1  the mean per-token log-probability of the steered answer under the
          *unsteered* model. An answer the base model would never have written
          is a damaged answer however short it is.
  cost 2  the perplexity of the steered model on a fixed neutral text, which
          is the same question asked of the model rather than of its output.
  floor   accuracy on short factual probes, so that "concise" is distinguished
          from "silent".

Vectors. The master .pnv holds one entry per layer; this slices it into a
single-layer .pnv for each layer and a windowed one for the first, middle and
last third and for all layers at once. With `--norm residual` (the default
here) each entry has been rescaled to the mean length of the residual stream
at its own hook point, so `steer_scale` is a fraction of the residual norm and
means the same thing at depth 2 and at depth 14. A window applies that
fraction at *every* layer it covers, which is a larger total edit than one
layer at the same number - which is why the honest comparison between a window
and a single layer is at equal damage, not at equal scale.

Generation runs on the server, one request per prompt with the `steer` and
`steer_scale` fields, so the model is loaded once for the whole sweep. The
server reads the .pnv by path in its own filesystem: `--server-vec-dir` is
that path when the server is on another machine, and `--push host:dir` copies
the files there first.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

from . import pnf


def post(url, body, timeout=1800):
    """One JSON request. The server answers every request, including its own
    400s, as JSON, so a failure arrives as a dict rather than an exception."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise SystemExit("%s: %s %s" % (url, e.code,
                                        e.read().decode("utf-8", "replace")[:400]))
    except urllib.error.URLError as e:
        raise SystemExit("%s: %s" % (url, e.reason))


def render(binary, model, question):
    """The chat template the engine itself would build for one user turn.
    `--dump-prompt` adds one newline of its own, which is removed here; asking
    the engine rather than re-implementing the template is the same rule the
    rest of the tools follow for tokenization."""
    r = subprocess.run([binary, model, "--dump-prompt", "--no-warm", "--", question],
                       capture_output=True)
    if r.returncode != 0:
        raise SystemExit("steer-sweep: --dump-prompt failed: %s"
                         % r.stderr.decode("utf-8", "replace").strip()[:300])
    out = r.stdout.decode("utf-8")
    return out[:-1] if out.endswith("\n") else out


# --------------------------------------------------------------- vectors ---

def windows(n_layers):
    """First, middle and last third of the stack, and all of it. A stack that
    does not divide by three gives the extra layers to the middle window,
    which is the one the experiment is about."""
    a = n_layers // 3
    b = n_layers - n_layers // 3
    return [("early", list(range(0, a))),
            ("middle", list(range(a, b))),
            ("late", list(range(b, n_layers))),
            ("all", list(range(0, n_layers)))]


def slice_pnv(master, out_dir, n_layers):
    """-> [(name, [layers], path)] for every single layer and every window."""
    hdr, entries = pnf.read_pnv(master)
    have = {int(l): (float(s), v) for l, s, v in entries}
    missing = [l for l in range(n_layers) if l not in have]
    if missing:
        raise SystemExit("%s: no entry for layer(s) %s; build the master vector "
                         "with every layer" % (master, missing))
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for name, ls in ([("l%02d" % l, [l]) for l in range(n_layers)] + windows(n_layers)):
        path = os.path.join(out_dir, "%s.pnv" % name)
        pnf.write_pnv(path, hdr["model"], hdr["hidden"], n_layers,
                      [(l, have[l][0], have[l][1]) for l in ls])
        out.append((name, ls, path))
    return out


def push(local_dir, target):
    """scp the whole directory of vectors to the machine the server runs on."""
    files = [os.path.join(local_dir, f) for f in sorted(os.listdir(local_dir))
             if f.endswith(".pnv")]
    r = subprocess.run(["scp", "-q"] + files + [target])
    if r.returncode != 0:
        raise SystemExit("steer-sweep: scp to %s failed" % target)
    print("pushed %d vectors to %s" % (len(files), target), file=sys.stderr)


# --------------------------------------------------------------- measures ---

def generate(url, question, steer, scale, max_tokens):
    """One greedy answer, with the vector applied if there is one."""
    body = {"messages": [{"role": "user", "content": question}],
            "temperature": 0, "max_tokens": max_tokens}
    if steer:
        body["steer"], body["steer_scale"] = steer, scale
    d = post(url + "/v1/chat/completions", body)
    ch = d["choices"][0]
    return (ch["message"]["content"], int(d["usage"]["completion_tokens"]),
            ch.get("finish_reason", ""))


def echo(url, text, steer=None, scale=1.0):
    """Every token of `text` and its log-probability under its own prefix."""
    body = {"prompt": text, "max_tokens": 0, "echo": True, "logprobs": 1,
            "temperature": 0}
    if steer:
        body["steer"], body["steer_scale"] = steer, scale
    lp = post(url + "/v1/completions", body)["choices"][0]["logprobs"]
    return lp["tokens"], lp["token_logprobs"]


def common_prefix(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def answer_logprob(url, prompt_text, prompt_tokens, answer):
    """The mean per-token log-probability of `answer` under the *unsteered*
    model, given the prompt. The boundary is found as the common prefix of the
    two token lists rather than assumed, because a BPE merge across the join
    would silently move it."""
    if not answer:
        return None, 0
    toks, lps = echo(url, prompt_text + answer)
    n = common_prefix(prompt_tokens, toks)
    tail = [x for x in lps[n:] if x is not None]
    if not tail:
        return None, 0
    return float(np.mean(tail)), len(tail)


def neutral_ppl(url, text, steer, scale):
    """exp of the mean negative log-likelihood of a fixed text under the
    steered model: the damage the vector does to the model rather than to one
    answer."""
    _, lps = echo(url, text, steer, scale)
    v = [x for x in lps if x is not None]
    return float(np.exp(-np.mean(v))), len(v)


def probe_accuracy(url, probes, steer, scale, max_tokens=48):
    """The fraction of short factual questions whose answer still contains a
    right answer. Case-folded containment, which is generous on purpose: the
    question is whether the content survived, not how it was phrased."""
    hit = 0
    for p in probes:
        text, _, _ = generate(url, p["prompt"], steer, scale, max_tokens)
        low = text.lower()
        if any(a.lower() in low for a in p["answers"]):
            hit += 1
    return hit / float(len(probes))


# ------------------------------------------------------------------- run ---

FIELDS = ["vector", "layers", "n_layers_steered", "scale", "n_prompts",
          "mean_tokens", "median_tokens", "frac_capped", "mean_chars",
          "len_ratio", "answer_logprob", "delta_logprob", "neutral_ppl",
          "ppl_ratio", "probe_acc", "seconds"]


def cell(url, name, layers, path, scale, prompts, rendered, ptoks, probes,
         neutral, max_tokens, answers_fp):
    t0 = time.time()
    steer = path
    lens, capped, chars, lps = [], 0, [], []
    for q, rp, pt in zip(prompts, rendered, ptoks):
        text, ntok, fin = generate(url, q, steer, scale, max_tokens)
        lens.append(ntok)
        chars.append(len(text))
        if fin == "length":
            capped += 1
        lp, _ = answer_logprob(url, rp, pt, text)
        if lp is not None:
            lps.append(lp)
        if answers_fp:
            json.dump({"vector": name, "scale": scale, "prompt": q,
                       "tokens": ntok, "finish": fin, "logprob": lp,
                       "answer": text}, answers_fp)
            answers_fp.write("\n")
            answers_fp.flush()
    row = {"vector": name, "layers": ",".join(str(l) for l in layers),
           "n_layers_steered": len(layers), "scale": scale,
           "n_prompts": len(prompts),
           "mean_tokens": round(float(np.mean(lens)), 2),
           "median_tokens": float(np.median(lens)),
           "frac_capped": round(capped / float(len(prompts)), 3),
           "mean_chars": round(float(np.mean(chars)), 1),
           "answer_logprob": (round(float(np.mean(lps)), 4) if lps else ""),
           "neutral_ppl": "", "probe_acc": "", "len_ratio": "",
           "delta_logprob": "", "ppl_ratio": ""}
    if neutral is not None:
        row["neutral_ppl"] = round(neutral_ppl(url, neutral, steer, scale)[0], 4)
    if probes:
        row["probe_acc"] = round(probe_accuracy(url, probes, steer, scale), 3)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def run(model, server, pairs=None, from_pnv=None, prompts=None, probes=None,
        neutral=None, scales="0.05,0.1,0.2,0.4", vec_dir="steer-vec",
        server_vec_dir=None, push_to=None, out="sweep.csv", answers=None,
        max_tokens=200, pool="mean", norm="residual", layers=None,
        binary=None, report=None, png=None, from_csv=None):
    if from_csv:
        return plot(from_csv, png) if png else 0
    if not server or not prompts:
        raise SystemExit("steer-sweep needs --server and --prompts (or "
                         "--from-csv with --plot)")
    from .steer import find_pinfer
    binary = find_pinfer(binary)
    url = server.rstrip("/")

    p = pnf.Pnf(model)
    n_layers = p.params["n_layers"]
    p.close()

    master = from_pnv
    if master is None:
        if not pairs:
            raise SystemExit("steer-sweep needs --pairs or --from-pnv")
        from . import steer as steer_mod
        os.makedirs(vec_dir, exist_ok=True)
        master = os.path.join(vec_dir, "master.pnv")
        steer_mod.run(model, master, pairs=pairs, layers=None, scale=1.0,
                      pool=pool, binary=binary, norm=norm,
                      report=report or os.path.join(vec_dir, "master.json"))

    vecs = slice_pnv(master, vec_dir, n_layers)
    if layers:
        want = set(layers.split(","))
        vecs = [v for v in vecs if v[0] in want]
        if not vecs:
            raise SystemExit("steer-sweep: --layers %s matched none of the "
                             "sliced vectors" % layers)
    if push_to:
        push(vec_dir, push_to)
    remote = server_vec_dir or os.path.abspath(vec_dir)

    qs = json.load(open(prompts))
    pr = json.load(open(probes)) if probes else []
    nt = open(neutral).read() if neutral else None
    rendered = [render(binary, model, q) for q in qs]
    ptoks = [echo(url, r)[0] for r in rendered]

    af = open(answers, "w") if answers else None
    rows = []
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()

        base = cell(url, "none", [], None, 0.0, qs, rendered, ptoks, pr, nt,
                    max_tokens, af)
        base["len_ratio"], base["delta_logprob"], base["ppl_ratio"] = 1.0, 0.0, 1.0
        rows.append(base)
        w.writerow(base)
        fh.flush()
        print("baseline: %.1f tokens, %.0f%% capped, logprob %s, ppl %s"
              % (base["mean_tokens"], 100 * base["frac_capped"],
                 base["answer_logprob"], base["neutral_ppl"]), file=sys.stderr)

        for name, ls, path in vecs:
            rpath = os.path.join(remote, os.path.basename(path))
            for sc in [float(x) for x in scales.split(",")]:
                r = cell(url, name, ls, rpath, sc, qs, rendered, ptoks, pr, nt,
                         max_tokens, af)
                r["len_ratio"] = round(r["mean_tokens"] / base["mean_tokens"], 4)
                if r["answer_logprob"] != "" and base["answer_logprob"] != "":
                    r["delta_logprob"] = round(r["answer_logprob"]
                                               - base["answer_logprob"], 4)
                if r["neutral_ppl"] != "" and base["neutral_ppl"] != "":
                    r["ppl_ratio"] = round(r["neutral_ppl"] / base["neutral_ppl"], 4)
                rows.append(r)
                w.writerow(r)
                fh.flush()
                print("%-8s scale %-6g  len %6.1f (%.2fx)  dlogp %8s  ppl %8s  "
                      "probe %5s  %.0fs"
                      % (name, sc, r["mean_tokens"], r["len_ratio"],
                         r["delta_logprob"], r["neutral_ppl"], r["probe_acc"],
                         r["seconds"]), file=sys.stderr)
    if af:
        af.close()
    print("%s: %d cells" % (out, len(rows)))
    if png:
        plot(out, png)
    return 0


# ------------------------------------------------------------------ plot ---

# The left panel is a magnitude against depth, so one hue, two ordinal steps;
# the right is four identities, with the middle third - the claim under test -
# on the highlight hue.
STEP = {-0.3: "#86b6ef", -0.5: "#1c5cab"}
WIN = {"early": "#2a78d6", "middle": "#eb6834", "late": "#1baf7a", "all": "#52514e"}
INK, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#f4f2ee"
BAD = "#e34948"


def curve(rs):
    """One vector's cells as (damage, length ratio, probe accuracy), worst
    damage last."""
    return sorted(((float(r["delta_logprob"]), float(r["len_ratio"]),
                    float(r["probe_acc"]) if r["probe_acc"] else None)
                   for r in rs), reverse=True)


def at_damage(rs, d):
    """The length ratio this vector buys at exactly damage `d`, by linear
    interpolation between the two scales that straddle it. None when the
    sweep never reached that much damage, or passed it at the first scale."""
    pts = curve(rs)
    if d > pts[0][0] or d < pts[-1][0]:
        return None
    for a, b in zip(pts, pts[1:]):
        if a[0] >= d >= b[0]:
            w = 0.0 if a[0] == b[0] else (a[0] - d) / (a[0] - b[0])
            return a[1] + w * (b[1] - a[1])
    return None


def plot(csv_path, png, title=None):
    """Two readings of the same sweep. On the left, what one layer buys at a
    damage the layers are all held to, against depth: the answer to "where in
    the stack". On the right, the windows as trade-off curves, where a vector
    is better than another only if its line passes below the other's at the
    same x."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(csv_path)))
    n_layers = 1 + max(int(r["layers"].split(",")[-1]) for r in rows
                       if r["vector"] != "none")
    base_acc = float([r for r in rows if r["vector"] == "none"][0]["probe_acc"] or 0)

    by = {}
    for r in rows:
        if r["vector"] != "none" and r["delta_logprob"] != "":
            by.setdefault(r["vector"], []).append(r)
    single = {int(rs[0]["layers"]): rs for n, rs in by.items()
              if n not in WIN and int(rs[0]["n_layers_steered"]) == 1}

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for a in ax:
        a.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(GRID)
        a.tick_params(colors=MUTED, labelsize=9)

    # -- left: what each depth buys, at a damage every layer is held to ------
    lo, hi = windows(n_layers)[1][1][0], windows(n_layers)[1][1][-1]
    ax[0].axvspan(lo - 0.5, hi + 0.5, color=BAND, zorder=0)
    ax[0].annotate("middle third", (0.5 * (lo + hi), 1.06), ha="center",
                   fontsize=9, color=MUTED)
    ax[0].axhline(1.0, color=GRID, lw=1)
    for d in (-0.3, -0.5):
        xs = sorted(single)
        ys = [at_damage(single[l], d) for l in xs]
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        ax[0].plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=6, mew=0,
                   lw=2, color=STEP[d], label="damage %.1f" % d, zorder=3)
    ax[0].set_xticks(range(0, n_layers, 1 if n_layers <= 20 else 2))
    ax[0].set_xlabel("layer the vector is added at", fontsize=9, color=MUTED)
    ax[0].set_ylabel("mean answer length / unsteered", fontsize=9, color=MUTED)
    ax[0].set_ylim(0.4, 1.12)
    ax[0].set_title("one layer at a time, every layer held to the same damage",
                    fontsize=10, color=INK, loc="left")
    ax[0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="lower right")

    # -- right: the windows, as trade-off curves ----------------------------
    ax[1].axhline(1.0, color=GRID, lw=1)
    ax[1].axvline(0.0, color=GRID, lw=1)
    ax[1].plot([0], [1], "o", ms=7, color=INK, zorder=5)
    ax[1].annotate("unsteered", (0, 1), textcoords="offset points",
                   xytext=(-8, 7), fontsize=9, color=MUTED, ha="right")
    lost = False
    allx = []
    for name in ("early", "middle", "late", "all"):
        if name not in by:
            continue
        pts = curve(by[name])
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        allx += x
        ax[1].plot(x, y, "-o", color=WIN[name], mew=0,
                   lw=3.0 if name == "middle" else 1.8,
                   ms=8 if name == "middle" else 5.5,
                   label="%s (%s-%s)" % (name, by[name][0]["layers"].split(",")[0],
                                         by[name][0]["layers"].split(",")[-1]),
                   zorder=5 if name == "middle" else 3)
        bad = [(a, b) for a, b, c in pts if c is not None and c < 0.8 * base_acc]
        if bad:
            ax[1].plot([p[0] for p in bad], [p[1] for p in bad], "x", color=BAD,
                       ms=9, mew=1.8, zorder=6,
                       label="_" if lost else "probes < 80% of baseline")
            lost = True
    # Past about -2 the answers are no longer English and their length
    # measures nothing, so the axis stops where the readable region does and
    # the broken cells run off the left. They are all in the CSV.
    ax[1].set_xlim(max(-2.05, min(allx) - 0.05) if allx else -2.05, 0.14)
    ax[1].set_ylim(0.0, 1.12)
    ax[1].set_xlabel("damage: mean log-prob of the answer under the unsteered\n"
                     "model, minus the unsteered baseline  (left is worse)",
                     fontsize=9, color=MUTED)
    ax[1].set_ylabel("mean answer length / unsteered", fontsize=9, color=MUTED)
    ax[1].set_title("windows of layers, the same scale at each layer in the window",
                    fontsize=10, color=INK, loc="left")
    ax[1].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")

    fig.suptitle(title or "Conciseness steering: how much shorter, at what cost",
                 fontsize=12, color=INK, x=0.008, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(png, dpi=150, facecolor="#fcfcfb")
    print("%s" % png)
    return 0
