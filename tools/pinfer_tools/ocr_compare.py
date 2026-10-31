"""ocr-compare: which OCR file reads *your* pages best, and how fast.

    pinfer-tools ocr-compare PAGES [MODEL.pnf | DIR ...] [-o OUT]

Files that score alike on a benchmark can differ a lot on one kind of
document (receipts, forms, handwriting, a newspaper's columns), and nobody but
you has your documents. So every page in PAGES goes through every OCR file
named (a .pnf, or a directory of them; ./models when none is), the way a user
runs one: `pinfer FILE --image PAGE --task document`, each file with its own
prompt, sampling and image budget. A file is an OCR file when it carries
ocr.tasks (core/ocr.h; `pinfer info` lists them). PINFER_OPTS reaches every
run, and is printed with the results when it is set.

The pages are png and jpg files, and PDFs when poppler's pdftoppm is on the
PATH, each page rendered 2048 px on its long edge (LightOnOCR-3's recipe) as
NAME.pK. A page's reference is, in this order:

  - the text you saved beside it as PAGE.ref.md or PAGE.txt, the best one;
  - a born-digital PDF's own text, through poppler's pdftotext;
  - only with --reference-url and --reference-model, a draft from any
    OpenAI-compatible endpoint (OpenRouter, or a bigger model on a `pinfer
    serve`), saved as PAGE.ref.md for you to correct. Until you do, it
    measures agreement with that model, its mistakes included.

A page without one still shows how far the files' answers are from each
other. Nothing reaches the network unless --reference-url is given.

A reference may mark the page's furniture, each running header, footer and
page number between <furniture> and </furniture> on a line of its own. Then
it counts neither for nor against a file, since Xiaomi-OCR-0's Document
prompt asks it to leave headers and footers out and the other two write
them, and how much of it each file wrote is reported beside the scores as
kept (ocrscore.py). A draft is asked to mark it, and tests/ocrcompare/odbref.py
marks OmniDocBench's; a PDF's text layer is counted whole.

One page at a time goes through each file in turn, so the files see the same
machine (a Pi warms up over a long run) and a run stopped early leaves every
file with the same pages done. Everything lands in OUT (PAGES/ocr-compare
unless -o): answers/FILE/PAGE.md with its log, which a rerun reuses while the
file, its prompt, the pinfer binary and PINFER_OPTS stay as they were, so a
stopped run resumes and a corrected reference costs no model time; scores.tsv,
a row for each page and file; and report.html, each page beside every answer,
whole in one file. The scores are ocrscore.py's.
"""
from __future__ import annotations

import base64
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

from . import ocrscore, pnf

IMAGE_EXT = (".png", ".jpg", ".jpeg")
LONG_EDGE = 2048                  # px, a PDF page's long edge (LightOnOCR-3's card)
DRAFT_MARK = "<!-- ocr-compare draft"
# What a draft is asked for: the whole page, its running headers, footers
# and page numbers marked as furniture, which then count neither way.
DRAFT_PROMPT = ("Transcribe all the text on this page in reading order, as Markdown. Put each "
                "running header, running footer and page number on a line of its own between "
                "<furniture> and </furniture>; footnotes are text, not furniture. Write tables "
                "as HTML and formulas as LaTeX. Copy the text exactly as printed, spelling and "
                "errors included: do not translate, summarize, correct it or describe "
                "pictures. Answer with the transcription only.")


def say(*a):
    print("ocr-compare:", *a, file=sys.stderr, flush=True)


def natural(s):
    """page2 before page10"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# -------------------------------------------------------------- pages ----

class Page:
    """One page: `image` is the file a model reads, `origin` the file in PAGES
    it comes from (the image itself, or the PDF it was rendered from)."""

    def __init__(self, id, image, origin, pdf_page=None, pdf_pages=None):
        self.id, self.image, self.origin = id, image, origin
        self.pdf_page, self.pdf_pages = pdf_page, pdf_pages


def _run(cmd):
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)


def pdf_pages(pdf, rendered):
    """A PDF's pages as Pages, each rendered once into `rendered`."""
    r = _run(["pdfinfo", pdf])
    m = re.search(rb"^Pages:\s+(\d+)", r.stdout, re.M)
    if r.returncode or not m:
        say("%s: pdfinfo cannot read it, skipped" % pdf)
        return []
    n, stem = int(m.group(1)), os.path.splitext(os.path.basename(pdf))[0]
    out = []
    for k in range(1, n + 1):
        png = os.path.join(rendered, "%s.p%d.png" % (stem, k))
        if not os.path.exists(png) or os.path.getmtime(png) < os.path.getmtime(pdf):
            r = _run(["pdftoppm", "-png", "-scale-to", str(LONG_EDGE), "-f", str(k), "-l", str(k),
                      "-singlefile", pdf, png[:-4]])
            if r.returncode or not os.path.exists(png):
                say("%s page %d: pdftoppm failed, skipped" % (pdf, k))
                continue
        out.append(Page("%s.p%d" % (stem, k), png, pdf, k, n))
    return out


def find_pages(pages_dir, out_dir):
    names = sorted(os.listdir(pages_dir), key=natural)
    pages = [Page(os.path.splitext(n)[0], os.path.join(pages_dir, n), os.path.join(pages_dir, n))
             for n in names if n.lower().endswith(IMAGE_EXT)]
    pdfs = [os.path.join(pages_dir, n) for n in names if n.lower().endswith(".pdf")]
    if pdfs and not (shutil.which("pdftoppm") and shutil.which("pdfinfo")):
        say("%d PDF%s skipped: reading one needs poppler's pdftoppm and pdfinfo "
            "(poppler-utils)" % (len(pdfs), "s" * (len(pdfs) > 1)))
        pdfs = []
    if pdfs:
        rendered = os.path.join(out_dir, "pages")
        os.makedirs(rendered, exist_ok=True)
        for pdf in pdfs:
            pages += pdf_pages(pdf, rendered)
    seen = {}
    for p in pages:
        if p.id in seen:
            raise SystemExit("ocr-compare: %s and %s are both page %s: rename one"
                             % (seen[p.id], p.origin, p.id))
        seen[p.id] = p.origin
    return sorted(pages, key=lambda p: natural(p.id))


# --------------------------------------------------------- references ----

def reference(page, pages_dir, rendered):
    """(text, where it came from), or (None, None)."""
    names = [page.id]
    if page.pdf_pages == 1:                     # a one-page PDF's text may be NAME.txt
        names.append(os.path.splitext(os.path.basename(page.origin))[0])
    for name in names:
        for ext in (".ref.md", ".txt"):
            path = os.path.join(pages_dir, name + ext)
            if os.path.exists(path):
                text = open(path, encoding="utf-8", errors="replace").read()
                if text.lstrip().startswith(DRAFT_MARK):
                    m = re.match(r"\s*<!-- ocr-compare draft by (.*?) \(", text)
                    return text, "draft by %s" % (m.group(1) if m else "a model")
                return text, "your " + os.path.basename(path)
    if page.pdf_page and shutil.which("pdftotext"):
        cache = os.path.join(rendered, page.id + ".pdftext.txt")
        if not os.path.exists(cache) or os.path.getmtime(cache) < os.path.getmtime(page.origin):
            r = _run(["pdftotext", "-f", str(page.pdf_page), "-l", str(page.pdf_page),
                      "-enc", "UTF-8", page.origin, "-"])
            with open(cache, "wb") as f:
                f.write(r.stdout if r.returncode == 0 else b"")
        text = open(cache, encoding="utf-8", errors="replace").read()
        if len("".join(text.split())) >= 16:      # a scan's layer is empty, or nearly
            return text, "the PDF's text layer"
    return None, None


def draft(page, pages_dir, url, model, key_env):
    """Ask an OpenAI-compatible endpoint to read the page, and save its answer
    beside the page as a reference marked for correction. Returns the path,
    or None with the reason said."""
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    mime = "image/png" if page.image.lower().endswith(".png") else "image/jpeg"
    data = base64.b64encode(open(page.image, "rb").read()).decode()
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, data)}},
                {"type": "text", "text": DRAFT_PROMPT}]}]}
    headers = {"Content-Type": "application/json"}
    if key_env:
        headers["Authorization"] = "Bearer " + os.environ[key_env]
    req = urllib.request.Request(endpoint, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            reply = json.load(r)
        text = reply["choices"][0]["message"]["content"]
        if isinstance(text, list):                       # content as parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    except Exception as e:                               # noqa: BLE001 - said, and the page goes on
        say("%s: no draft from %s: %s" % (page.id, endpoint, e))
        return None
    path = os.path.join(pages_dir, page.id + ".ref.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("%s by %s (%s), %s: a model's reading, mistakes included. Correct it against "
                "the page, then delete this line. -->\n\n%s\n"
                % (DRAFT_MARK, model, endpoint, datetime.date.today().isoformat(), text.strip()))
    return path


# -------------------------------------------------------------- files ----

class Model:
    """One OCR file, how it is asked to read a page, and where its answers go."""

    def __init__(self, path, stem, key, name, digest, kind, prompt):
        self.path, self.stem, self.key, self.name, self.digest = path, stem, key, name, digest
        self.kind, self.prompt = kind, prompt      # kind: task, prompt or image.prompt
        self.label = name


def file_id(p):
    """What a file's answers depend on: the header's digest covers the weights
    only, and a retag changes the sampling, the image budget or the tasks
    without touching them, so the params and the metadata are hashed in."""
    tables = json.dumps([p.digest.hex(), sorted(p.params.items()), sorted(p.meta.items())])
    return hashlib.sha256(tables.encode()).hexdigest()


def how_to_ask(meta, task, prompt):
    """(kind, the prompt text sent), or (None, why not)."""
    if prompt is not None:
        return "prompt", prompt
    try:
        tasks = json.loads(meta.get("ocr.tasks", "[]"))
    except ValueError:
        tasks = []
    for t in tasks if isinstance(tasks, list) else []:
        if isinstance(t, dict) and t.get("id") == task:
            if t.get("slot"):
                return None, "its %s task needs %s for each page" % (
                    task, "fields" if t["slot"] == "fields" else "a question")
            return "task", t.get("prompt", "")
    if task == "document" and "image.prompt" in meta:
        return "image.prompt", meta["image.prompt"]      # a file from before ocr.tasks
    if tasks:
        return None, "it has no %s task (it has %s)" % (
            task, ", ".join(str(t.get("id")) for t in tasks if isinstance(t, dict)))
    return None, "it carries no ocr.tasks"


def find_models(specs, task, prompts):
    paths, named = [], set()
    for spec in specs or ["models"]:
        if os.path.isdir(spec):
            paths += sorted((os.path.join(spec, n) for n in os.listdir(spec) if n.endswith(".pnf")),
                            key=natural)
        elif os.path.isfile(spec):
            paths.append(spec)
            named.add(spec)
        else:
            raise SystemExit("ocr-compare: no file or directory %s%s" % (
                spec, "; name the OCR files to compare" if not specs else ""))
    models, used, seen, skipped = [], set(), set(), 0
    for path in paths:
        if os.path.realpath(path) in seen:                  # named twice, as a file and a directory's
            continue
        seen.add(os.path.realpath(path))
        base = os.path.basename(path)
        stem = base[:-4] if base.endswith(".pnf") else base
        try:
            with pnf.Pnf(path) as p:
                meta, name, digest = p.meta, p.name or stem, file_id(p)
        except SystemExit as e:                          # not a .pnf this build reads
            if path in named:
                raise
            say("skipped %s: %s" % (path, e))
            continue
        kind, prompt = how_to_ask(meta, task, prompts.get(stem))
        if kind is None:
            if path in named:
                raise SystemExit("ocr-compare: %s cannot read a page with --task %s: %s. Give "
                                 "its prompt with --prompt %s=TEXT (or =@FILE)"
                                 % (path, task, prompt, stem))
            skipped += 1
            continue
        key = stem
        while key in used:
            key += "+"
        used.add(key)
        models.append(Model(path, stem, key, name, digest, kind, prompt))
    names = [m.name for m in models]
    for m in models:                          # two builds of one model: their file names
        if names.count(m.name) > 1:
            m.label = m.key
    if skipped:
        say("%d file%s without a %s task left out" % (skipped, "s" * (skipped > 1), task))
    unused = set(prompts) - {m.stem for m in models}
    if unused:
        raise SystemExit("ocr-compare: --prompt names %s, which is none of the files"
                         % ", ".join(sorted(unused)))
    return models


# ------------------------------------------------------------ reading ----

STATS = re.compile(r"\[prefill (\d+) tok in (\d+) ms = [\d.]+ tok/s \| decode (\d+) tok in (\d+) ms")
READY = re.compile(r"ready in ([\d.]+) s")


def engine_id(path):
    """The engine's identity: the sha256 of the binary, so that a rebuild
    under the same name is another engine (its answers and its speed both
    move with the kernels)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# what a file's answers depend on, beyond the page, and how a change is said
CHANGED = (("digest", "another version of the file"), ("task", "another task"),
           ("ask", "another prompt"), ("engine", "another pinfer binary"),
           ("pinfer_opts", "other PINFER_OPTS"))


def settle(model, ans_dir, task, engine):
    """The answers model.key already has in ans_dir, kept when they came from
    this file, asked this way, by this engine, with these PINFER_OPTS; else
    cleared."""
    want = {"file": os.path.abspath(model.path), "digest": model.digest, "task": task,
            "ask": [model.kind, model.prompt], "engine": engine[1], "pinfer": engine[0],
            "pinfer_opts": os.environ.get("PINFER_OPTS", "")}
    os.makedirs(ans_dir, exist_ok=True)
    rj = os.path.join(ans_dir, "run.json")
    try:
        had = json.load(open(rj, encoding="utf-8"))
    except (OSError, ValueError):
        had = None
    changed = [why for k, why in CHANGED if had is not None and had.get(k) != want[k]]
    if changed:
        old = [n for n in os.listdir(ans_dir) if n.endswith((".md", ".json", ".log"))]
        say("the answers in %s came from %s: reading those pages again"
            % (ans_dir, " and ".join(changed)))
        for n in old:
            os.remove(os.path.join(ans_dir, n))
    with open(rj, "w", encoding="utf-8") as f:
        json.dump(want, f, ensure_ascii=False, indent=1)
    if model.kind == "prompt":
        with open(os.path.join(ans_dir, "prompt.txt"), "w", encoding="utf-8") as f:
            f.write(model.prompt)


def read_page(pinfer, model, page, ans_dir, task):
    """One page through one file, the way a user runs it; its answer, log and
    numbers are saved. Returns the numbers."""
    cmd = [pinfer, model.path, "--image", page.image]
    if model.kind == "task":
        cmd += ["--task", task]
    elif model.kind == "prompt":
        cmd += ["--file", os.path.join(ans_dir, "prompt.txt")]
    # image.prompt: no prompt at all, and the CLI asks the file's own question
    t0 = time.monotonic()
    r = _run(cmd)
    wall = time.monotonic() - t0
    log = r.stderr.decode("utf-8", "replace")
    stats, ready = STATS.search(log), READY.search(log)
    load = float(ready.group(1)) if ready else 0.0
    # "[length]" at -n's cap, "[length: N tokens, the T task's cap; ...]" at
    # the task's own, which a run with no -n has (core/ocr.c)
    finish = ("error" if r.returncode else "context" if "[context full]" in log
              else "length" if "\n[length" in log else "stop")
    rec = {"seconds": round(wall - load, 3), "wall": round(wall, 3), "load": load,
           "finish": finish, "returncode": r.returncode, "command": cmd}
    if stats:
        rec.update(prefill_tokens=int(stats.group(1)), prefill_ms=int(stats.group(2)),
                   tokens=int(stats.group(3)), decode_ms=int(stats.group(4)))
    base = os.path.join(ans_dir, page.id)
    with open(base + ".log", "w", encoding="utf-8") as f:
        f.write(log)
    if not r.returncode:
        with open(base + ".md.part", "wb") as f:
            f.write(r.stdout)
        os.replace(base + ".md.part", base + ".md")
    else:
        rec["error"] = (log.strip().splitlines() or ["exit %d" % r.returncode])[-1]
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    return rec


def answer_of(ans_dir, page):
    """(answer text or None, numbers or None) saved for a page."""
    base = os.path.join(ans_dir, page.id)
    try:
        rec = json.load(open(base + ".json", encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if rec.get("returncode") or not os.path.exists(base + ".md"):
        return None, rec
    return open(base + ".md", encoding="utf-8", errors="replace").read(), rec


# ------------------------------------------------------------ scoring ----

def capped(c):
    """A page's CER as it enters a mean: at most 1, a page lost, so that one
    answer that runs on does not outweigh every other page. On the 40
    OmniDocBench pages of the layout trial (tests/ocrcompare/odbref.py's
    references, furniture marked), LightOnOCR-3's grounding against
    OvisOCR3's JSON: one loop (CER 11.1) leaves the uncapped difference at
    t 1.25; capped it is t 2.66, beside word F1's 2.13 (and, against the
    body alone, the benchmark's own bounded edit distance's 2.76)."""
    return None if c is None else min(c, 1.0)


def score(pages, models, answers, marks):
    """Per page and file: the scores against the reference (marks: each
    page's ocrscore.marked), and the answer's CER against every other file's
    answer. ref_chars is the reference's body, what CER is over."""
    out = {}
    for p in pages:
        R, free = marks[p.id]
        fur = int(free.sum()) if free is not None else 0
        plains = {}
        for m in models:
            text, rec = answers[m.key][p.id]
            if text is not None:
                plains[m.key] = ocrscore.plain(text)
        for m in models:
            text, rec = answers[m.key][p.id]
            row = {"rec": rec or {}, "plain": plains.get(m.key),
                   "ref_chars": ((len(R) - fur) or None) if R is not None else None,
                   "furniture_chars": fur}
            A = plains.get(m.key)
            if A is not None and R is not None:
                row.update(ocrscore.scores(A, R, free) or {})
            out[p.id, m.key] = row
        keys = [m.key for m in models if m.key in plains]
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                d = ocrscore.distance(plains[a], plains[b])
                out[p.id, a].setdefault("vs", {})[b] = d / len(plains[b]) if plains[b] else None
                out[p.id, b].setdefault("vs", {})[a] = d / len(plains[a]) if plains[a] else None
    return out


def summarize(pages, models, scores, refs):
    """The numbers the summary and the page share: per file means, and the
    page-paired differences between files."""
    answered = [p for p in pages if all(scores[p.id, m.key]["plain"] is not None for m in models)]
    scored = [p for p in answered if scores[p.id, models[0].key]["ref_chars"]]
    marked = [p for p in scored if scores[p.id, models[0].key]["furniture_chars"]]
    per = {}
    for m in models:
        rows = [scores[p.id, m.key] for p in answered]
        sc = [scores[p.id, m.key] for p in scored]
        recs = [r["rec"] for r in rows]
        per[m.key] = {
            "cer": _mean([capped(r["cer"]) for r in sc]),
            "f1": _mean([r["f1"] for r in sc]),
            "kept": _mean([r.get("kept") for r in sc]),
            "seconds": _mean([r.get("seconds") for r in recs]),
            "tokens": _mean([r.get("tokens") for r in recs]),
            "cut": sum(1 for r in recs if r.get("finish") in ("context", "length")),
            "over": sum(1 for r in sc if r["cer"] > 1),
            "failed": sum(1 for p in pages if scores[p.id, m.key]["plain"] is None),
        }
    pairs = []
    for metric, pick, sets, better in (
            ("CER", lambda r: capped(r.get("cer")), scored, min),
            ("F1", lambda r: r.get("f1"), scored, max),
            ("s/page", lambda r: r["rec"].get("seconds"), answered, min)):
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                va = [pick(scores[p.id, a.key]) for p in sets]
                vb = [pick(scores[p.id, b.key]) for p in sets]
                keep = [k for k in range(len(sets)) if va[k] is not None and vb[k] is not None]
                if len(keep) < 2:
                    continue
                va, vb = [va[k] for k in keep], [vb[k] for k in keep]
                ma, mb = sum(va) / len(va), sum(vb) / len(vb)
                if better(ma, mb) == mb and ma != mb:      # the better one first
                    a_, b_, va, vb, ma, mb = b, a, vb, va, mb, ma
                else:
                    a_, b_ = a, b
                mean, se, t, n = ocrscore.paired(va, vb)
                need = ocrscore.real_t(n)
                pairs.append({"metric": metric, "a": a_, "b": b_, "ma": ma, "mb": mb,
                              "diff": mean, "se": se, "t": t, "n": n, "need": need,
                              "real": not math.isnan(t) and abs(t) >= need})
    agree = {}
    bare = [p for p in answered if refs[p.id][0] is None]
    for a in models:
        for b in models:
            if a is not b:
                agree[a.key, b.key] = _mean([capped(scores[p.id, a.key].get("vs", {}).get(b.key))
                                             for p in bare])
    return {"answered": answered, "scored": scored, "marked": marked, "bare": bare, "per": per,
            "pairs": pairs, "agree": agree}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _f(x, fmt):
    return "-" if x is None else fmt % x


# ------------------------------------------------------------- output ----

def write_tsv(path, pages, models, scores, refs):
    cols = ["page", "file", "reference", "ref_chars", "furniture_chars", "chars", "cer", "f1",
            "precision", "recall", "kept", "seconds", "tokens", "prefill_tokens", "prefill_ms",
            "decode_ms", "finish"]
    cols += ["cer_vs_" + m.key for m in models]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for p in pages:
            for m in models:
                s, rec = scores[p.id, m.key], scores[p.id, m.key]["rec"]
                row = [p.id, m.key, refs[p.id][1] or "", s["ref_chars"], s["furniture_chars"],
                       len(s["plain"]) if s["plain"] is not None else None,
                       _r(s.get("cer")), _r(s.get("f1")), _r(s.get("p")), _r(s.get("r")),
                       _r(s.get("kept")),
                       rec.get("seconds"), rec.get("tokens"), rec.get("prefill_tokens"),
                       rec.get("prefill_ms"), rec.get("decode_ms"), rec.get("finish")]
                row += [_r(s.get("vs", {}).get(o.key)) for o in models]
                f.write("\t".join("" if v is None else str(v) for v in row) + "\n")


def _r(x):
    return None if x is None else round(x, 4)


def ref_line(pages, refs):
    kinds = {}
    for p in pages:
        src = refs[p.id][1]
        k = ("draft" if src.startswith("draft by") else "pdf" if src.startswith("the PDF")
             else "yours") if src else "none"
        kinds.setdefault(k, []).append(src)
    parts = []
    if "yours" in kinds:
        parts.append("%d from your files beside the pages" % len(kinds["yours"]))
    if "pdf" in kinds:
        parts.append("%d from a PDF's text layer (a formula there is plain text, not LaTeX, "
                     "and a scan's layer is an earlier OCR's)" % len(kinds["pdf"]))
    if "draft" in kinds:
        who = sorted({s[len("draft by "):] for s in kinds["draft"]})
        parts.append("%d drafted by %s and not yet corrected: on those, a score is agreement "
                     "with %s, its mistakes included" % (len(kinds["draft"]), ", ".join(who),
                                                         "that model" if len(who) == 1 else "those models"))
    if "none" in kinds:
        parts.append("%d without one" % len(kinds["none"]))
    return "references: " + "; ".join(parts)


def print_summary(models, pages, summ, refs, task):
    w = max(len(m.label) for m in models) + 2
    pr = print       # stdout, the results; progress went to stderr
    opts = os.environ.get("PINFER_OPTS")
    pr("%d page%s through %d file%s, task %s%s" % (
        len(pages), "s" * (len(pages) != 1), len(models), "s" * (len(models) != 1), task,
        ", PINFER_OPTS=%r" % opts if opts else ""))
    pr(ref_line(pages, refs))
    per, n_sc, n_ans = summ["per"], len(summ["scored"]), len(summ["answered"])
    n_mk = len(summ["marked"])
    pr("%-*s %7s %7s %6s %8s %7s %5s" % (w, "file", "CER", "F1", "kept", "s/page", "tokens", "cut"))
    for m in models:
        q = per[m.key]
        pr("%-*s %7s %7s %6s %8s %7s %5d%s" % (
            w, m.label, _f(q["cer"], "%.3f"), _f(q["f1"], "%.3f"), _f(q["kept"], "%.2f"),
            _f(q["seconds"], "%.1f"), _f(q["tokens"], "%.0f"), q["cut"],
            "   failed on %d page%s" % (q["failed"], "s" * (q["failed"] > 1)) if q["failed"] else ""))
    if n_sc:
        over = sum(per[m.key]["over"] for m in models)
        pr("CER and F1 over the %d page%s with a reference that every file read, a page's CER "
           "counting at most 1%s;" % (n_sc, "s" * (n_sc != 1), " (%d answer%s passed it)" % (
               over, "s" * (over > 1)) if over else ""))
    if n_mk:
        pr("kept: how much of the running headers, footers and page numbers a file wrote, on the "
           "%d page%s whose reference marks them <furniture>, where they count neither for nor "
           "against CER and F1;" % (n_mk, "s" * (n_mk != 1)))
    if n_sc > n_mk:
        pr("on %d page%s the reference marks none, so there they count like any text: a file "
           "that leaves them out (Xiaomi-OCR-0's Document prompt asks it to) is charged for the "
           "ones the reference has, and one that writes them for the ones it leaves out;"
           % (n_sc - n_mk, "s" * (n_sc - n_mk != 1)))
    pr("s/page from the file loaded to the answer's end (the picture, prefill, decode), over "
       "%d page%s; cut: answers a cap or the context ended" % (n_ans, "s" * (n_ans != 1)))
    real = [q for q in summ["pairs"] if q["real"]]
    if real:
        pr("differences past |t| 2, paired by page, the better file first (on fewer than "
           "about 60 pages it takes more: t's 5% point):")
        for q in real:
            fmt = "%.1f" if q["metric"] == "s/page" else "%.3f"
            pr("  %-6s  %s %s, %s %s  (%+.4g, t %.2f%s, %d pages)" % (
                q["metric"], q["a"].label, fmt % q["ma"], q["b"].label, fmt % q["mb"],
                q["diff"], q["t"], ", past %.2f" % q["need"] if q["need"] > 2 else "", q["n"]))
    if len(models) > 1 and n_sc == 1:
        pr("one page with a reference has no spread to pair: telling two files apart takes two "
           "or more")
    elif len(models) > 1 and n_sc and not any(q["metric"] != "s/page" for q in real):
        pr("no two files' CER or F1 differ past |t| %.2f, paired by page, on these %d pages: "
           "more pages would tell a smaller difference" % (ocrscore.real_t(n_sc), n_sc))
    if summ["bare"] and len(models) > 1:
        nb = len(summ["bare"])
        pr("on the %d page%s without a reference, how far apart the answers are (the CER of the "
           "row's answer against the column's):" % (nb, "s" * (nb != 1)))
        pr("%-*s" % (w + 3, "") + "".join("%9s" % ("[%d]" % (i + 1)) for i in range(len(models))))
        for i, a in enumerate(models):
            pr("[%d] %-*s" % (i + 1, w - 1, a.label) + "".join(
                "%9s" % ("-" if a is b else _f(summ["agree"][a.key, b.key], "%.3f")) for b in models))
        pr("a file that leaves headers and footers out (Xiaomi-OCR-0's Document prompt asks it "
           "to) is that much further from the files that write them; to score against the page "
           "itself, save its text beside it as PAGE.ref.md or PAGE.txt, each header, footer and "
           "page number between <furniture> and </furniture>")


# ---------------------------------------------------------------- run ----

def find_pinfer(given):
    for p in [given] if given else ["./pinfer", shutil.which("pinfer")]:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    raise SystemExit("ocr-compare: %s" % ("%s is not an executable" % given if given else
                                       "no ./pinfer and no pinfer on the PATH: build it, or "
                                       "name it with --pinfer"))


def parse_prompts(items):
    out = {}
    for kv in items:
        if "=" not in kv:
            raise SystemExit("ocr-compare: --prompt %r: expected FILE=TEXT or FILE=@PATH" % kv)
        k, v = kv.split("=", 1)
        k = os.path.basename(k)
        out[k[:-4] if k.endswith(".pnf") else k] = open(v[1:], encoding="utf-8").read() \
            if v.startswith("@") else v
    return out


def run(pages_dir, specs, out_dir=None, task="document", prompts=(), pinfer=None,
        ref_url=None, ref_model=None, ref_key_env=None):
    if not os.path.isdir(pages_dir):
        raise SystemExit("ocr-compare: %s is not a directory of pages" % pages_dir)
    if bool(ref_url) != bool(ref_model):
        raise SystemExit("ocr-compare: --reference-url and --reference-model go together")
    if ref_key_env and not os.environ.get(ref_key_env):
        raise SystemExit("ocr-compare: --reference-key-env names %s, which is not set" % ref_key_env)
    out_dir = out_dir or os.path.join(pages_dir, "ocr-compare")
    os.makedirs(out_dir, exist_ok=True)
    pinfer = find_pinfer(pinfer)
    engine = (os.path.abspath(pinfer), engine_id(pinfer))
    models = find_models(specs, task, parse_prompts(prompts))
    if not models:
        raise SystemExit("ocr-compare: no OCR file to run (a file is one when it carries ocr.tasks)")
    pages = find_pages(pages_dir, out_dir)
    if not pages:
        raise SystemExit("ocr-compare: no page in %s (png, jpg, or a PDF with poppler)" % pages_dir)
    rendered = os.path.join(out_dir, "pages")

    # the answers: each page through every file, then the next page
    dirs = {m.key: os.path.join(out_dir, "answers", m.key) for m in models}
    for m in models:
        settle(m, dirs[m.key], task, engine)
    todo = [(p, m) for p in pages for m in models
            if not os.path.exists(os.path.join(dirs[m.key], p.id + ".md"))]
    if todo:
        say("%d page%s, %d file%s: %d answer%s to read, %d already here" % (
            len(pages), "s" * (len(pages) > 1), len(models), "s" * (len(models) > 1),
            len(todo), "s" * (len(todo) > 1), len(pages) * len(models) - len(todo)))
    t0, stopped = time.monotonic(), False
    try:
        for i, (p, m) in enumerate(todo, 1):
            rec = read_page(pinfer, m, p, dirs[m.key], task)
            say("[%d/%d, %s in] %s, %s: %s" % (
                i, len(todo), _clock(time.monotonic() - t0), p.id, m.label,
                "failed: %s" % rec["error"] if rec.get("error") else "%.1f s, %s tokens%s" % (
                    rec["seconds"], rec.get("tokens", "?"),
                    "" if rec["finish"] == "stop" else ", the %s ended it" % rec["finish"])))
    except KeyboardInterrupt:
        # an answer is saved only once its run has ended, so none is half-written
        stopped = True
        say("stopped after %s: these are the pages every file has read, and the same "
            "command goes on from here" % _clock(time.monotonic() - t0))
    answers = {m.key: {p.id: answer_of(dirs[m.key], p) for p in pages} for m in models}

    # the references: yours, a PDF's own text, then a draft when one was asked for
    refs = {p.id: reference(p, pages_dir, rendered) for p in pages}
    if ref_url:
        for p in pages:
            if refs[p.id][0] is None:
                say("%s: asking %s for a draft" % (p.id, ref_model))
                if draft(p, pages_dir, ref_url, ref_model, ref_key_env):
                    refs[p.id] = reference(p, pages_dir, rendered)

    # each reference as it is scored, its furniture marked where it marks any
    marks = {p.id: ocrscore.marked(refs[p.id][0]) if refs[p.id][0] is not None else (None, None)
             for p in pages}
    scores = score(pages, models, answers, marks)
    summ = summarize(pages, models, scores, refs)
    tsv, page = os.path.join(out_dir, "scores.tsv"), os.path.join(out_dir, "report.html")
    write_tsv(tsv, pages, models, scores, refs)
    from . import ocrreport
    ocrreport.write(page, pages, models, answers, scores, refs, marks, summ, task,
                    ref_line(pages, refs))
    print_summary(models, pages, summ, refs, task)
    print("wrote %s and %s" % (tsv, page))
    return 130 if stopped else 0


def _clock(s):
    s = int(s)
    return "%d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60) if s >= 3600 else "%d:%02d" % (s // 60, s % 60)
