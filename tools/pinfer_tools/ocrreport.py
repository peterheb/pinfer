"""ocrreport: ocr-compare's results as one HTML file that needs nothing else.

Each page sits beside a tab for every file's answer and one for the
reference, and the whole page switches between three views of the answers:
as the file wrote it, as it was scored (ocrscore.plain), and against the
reference word by word. Tabs and views are CSS alone, and the pictures are in
the file, so it opens offline and survives being mailed. With Pillow a picture
goes in as a JPEG 1600 px on its long edge; without it, as its own bytes, and
one over 4 MB is linked instead, beside the page.
"""
from __future__ import annotations

import base64
import datetime
import difflib
import html
import io
import os
import re

from . import ocrscore

MAX_EMBED = 4 << 20
_TOKEN = re.compile(r"[%s]|[^\s%s]+" % (ocrscore._CJK, ocrscore._CJK))
_IS_CJK = re.compile(r"[%s]" % ocrscore._CJK)

CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mute:#6b6a64;--line:#dcd9d0;--card:#fff;--acc:#2f5d8a;
--del:#b3261e;--delbg:#fbe4e1;--ins:#1e6b35;--insbg:#e0f2e5}
@media (prefers-color-scheme:dark){:root{--bg:#171715;--fg:#e9e7e1;--mute:#a19f97;--line:#3a3934;
--card:#20201d;--acc:#8ab4dd;--del:#ff9b92;--delbg:#4a1f1b;--ins:#8fd6a2;--insbg:#173a22}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header,main{max-width:1500px;margin:0 auto;padding:0 16px}
h1{font-size:1.5rem;margin:24px 0 4px}h2{font-size:1.1rem;margin:0 0 8px;word-break:break-all}
p.note,small,.mute{color:var(--mute)}
table.sum{border-collapse:collapse;margin:12px 0;font-variant-numeric:tabular-nums}
table.sum th,table.sum td{padding:4px 12px;border-bottom:1px solid var(--line);text-align:right}
table.sum th:first-child,table.sum td:first-child{text-align:left}
ul.pairs{margin:6px 0;padding-left:20px}
.views{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);
padding:8px 16px;display:flex;gap:16px;flex-wrap:wrap;align-items:center}
#v-w,#v-s,#v-d{position:absolute;opacity:0;pointer-events:none}
.views label{cursor:pointer;padding:3px 10px;border:1px solid var(--line);border-radius:14px}
#v-w:checked~.views label[for=v-w],#v-s:checked~.views label[for=v-s],
#v-d:checked~.views label[for=v-d]{background:var(--acc);border-color:var(--acc);color:var(--bg)}
#v-w:checked~main .s,#v-w:checked~main .d,#v-s:checked~main .w,#v-s:checked~main .d,
#v-d:checked~main .w,#v-d:checked~main .s{display:none}
section.page{background:var(--card);border:1px solid var(--line);border-radius:8px;
margin:16px 0;padding:16px}
.cols{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:16px;align-items:start}
figure{margin:0;position:sticky;top:52px}
@media (max-width:900px){.cols{grid-template-columns:minmax(0,1fr)}.views,figure{position:static}}
figure img{width:100%;height:auto;border:1px solid var(--line);border-radius:4px;background:#fff}
.tabs>input{position:absolute;opacity:0;pointer-events:none}
.tabs>label{display:inline-block;cursor:pointer;padding:4px 10px;margin:0 4px 6px 0;
border:1px solid var(--line);border-radius:6px;font-size:.9rem}
.tabs>input:checked+label{border-color:var(--acc);box-shadow:inset 0 -2px 0 var(--acc)}
.tabs>input:focus-visible+label{outline:2px solid var(--acc)}
.panel{display:none}
.nums{font-size:.85rem;color:var(--mute);margin:2px 0 6px;font-variant-numeric:tabular-nums}
pre{white-space:pre-wrap;word-wrap:break-word;margin:0;padding:10px;max-height:78vh;overflow:auto;
background:var(--bg);border:1px solid var(--line);border-radius:4px;
font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
del{color:var(--del);background:var(--delbg);text-decoration:line-through}
ins{color:var(--ins);background:var(--insbg);text-decoration:underline}
.f,del.f{color:var(--mute);background:none}
"""


def _esc(s):
    return html.escape(s or "", quote=True)


def image_src(path, page_dir):
    """The picture as a data: URL, or a link beside the page when it is too
    big to carry."""
    data, mime = None, None
    try:
        from PIL import Image, ImageOps        # an enhancement: smaller pictures
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)   # as pinfer reads it (core/image.c)
            im.thumbnail((1600, 1600))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=80)
            data, mime = buf.getvalue(), "image/jpeg"
    except Exception:                          # noqa: BLE001 - no Pillow, or it cannot read it
        data = open(path, "rb").read()
        mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    if len(data) > MAX_EMBED:
        return os.path.relpath(os.path.abspath(path), os.path.abspath(page_dir))
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())


# how each kind of word in a diff is drawn: the reference's furniture dimmed,
# struck as well where the answer left it out, since it counts neither way
_DRAW = {"del": ("<del>", "</del>"), "ins": ("<ins>", "</ins>"),
         "f": ("<span class=f>", "</span>"), "fdel": ("<del class=f>", "</del>")}


def diff_html(answer, ref, free=None):
    """The answer against the reference, word by word: struck what the
    reference has and the answer lacks, underlined what the answer adds,
    dimmed the reference's furniture (free, ocrscore.marked) and what the
    answer wrote in its place, with a space between words and none beside a
    CJK character, as ocrscore.plain writes them."""
    a = _TOKEN.findall(answer)
    rs = list(_TOKEN.finditer(ref))
    r = [m.group(0) for m in rs]
    fur = [free is not None and bool(free[m.start()]) for m in rs]
    # exact on a page's worth; past that, difflib's heuristic for popular
    # words keeps a runaway answer from taking minutes
    sm = difflib.SequenceMatcher(None, r, a, autojunk=len(a) * len(r) > 4e7)
    marked = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            marked += [(r[k], "f" if fur[k] else None) for k in range(i1, i2)]
        if op in ("delete", "replace"):
            marked += [(r[k], "fdel" if fur[k] else "del") for k in range(i1, i2)]
        if op in ("insert", "replace"):
            tag = "f" if op == "replace" and all(fur[i1:i2]) else "ins"
            marked += [(t, tag) for t in a[j1:j2]]
    out, open_ = [], None
    for i, (t, tag) in enumerate(marked):
        if tag != open_ and open_:
            out.append(_DRAW[open_][1])
        if i and not (_IS_CJK.match(t[:1]) or _IS_CJK.match(marked[i - 1][0][-1:])):
            out.append(" ")
        if tag != open_:
            out.append(_DRAW[tag][0] if tag else "")
            open_ = tag
        out.append(_esc(t))
    if open_:
        out.append(_DRAW[open_][1])
    return "".join(out)


def dimmed(text, free):
    """A plain text with its furniture's characters dimmed."""
    if free is None:
        return _esc(text)
    out, k = [], 0
    while k < len(text):
        e = k
        while e < len(text) and free[e] == free[k]:
            e += 1
        out.append('<span class=f>%s</span>' % _esc(text[k:e]) if free[k] else _esc(text[k:e]))
        k = e
    return "".join(out)


def written(text):
    """A reference as written, its <furniture> parts dimmed."""
    out, at = [], 0
    for m in ocrscore.FURNITURE.finditer(text):
        out.append(_esc(text[at:m.start()]) + '<span class=f>%s</span>' % _esc(m.group(0)))
        at = m.end()
    return "".join(out) + _esc(text[at:])


def _num(x, fmt="%.3f"):
    return "-" if x is None else fmt % x


def summary_html(models, summ, refline, task):
    per = summ["per"]
    rows = "".join(
        "<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%d</td></tr>" % (
            _esc(m.label), _num(per[m.key]["cer"]), _num(per[m.key]["f1"]),
            _num(per[m.key]["kept"], "%.2f"), _num(per[m.key]["seconds"], "%.1f"),
            _num(per[m.key]["tokens"], "%.0f"), per[m.key]["cut"]) for m in models)
    n_mk, n_un = len(summ["marked"]), len(summ["scored"]) - len(summ["marked"])
    furniture = (" Headers, footers kept: how much of the running headers, footers and page numbers"
                 " a file wrote, on the %d page%s whose reference marks them as furniture (dimmed"
                 " below), where they count neither for nor against CER and F1."
                 % (n_mk, "s" * (n_mk != 1)) if n_mk else "")
    if n_un:
        furniture += (" On %d page%s the reference marks none, so there they count like any text:"
                      " a file that leaves them out (Xiaomi-OCR-0's Document prompt asks it to) is"
                      " charged for the ones the reference has, and one that writes them for the"
                      " ones it leaves out." % (n_un, "s" * (n_un != 1)))
    real = [q for q in summ["pairs"] if q["real"]]
    if real:
        pairs = ("<p>Differences past |t| 2, paired by page, the better file first (on fewer than "
                 "about 60 pages it takes more, t's 5% point):</p><ul class=pairs>" + "".join(
                     "<li>%s: %s %s, %s %s (%+.4g, t %.2f%s, %d pages)</li>" % (
                         q["metric"], _esc(q["a"].label),
                         _num(q["ma"], "%.1f" if q["metric"] == "s/page" else "%.3f"),
                         _esc(q["b"].label), _num(q["mb"], "%.1f" if q["metric"] == "s/page" else "%.3f"),
                         q["diff"], q["t"], ", past %.2f" % q["need"] if q["need"] > 2 else "", q["n"])
                     for q in real) + "</ul>")
    else:
        pairs = ("<p>No two files differ past |t| 2 (or t's 5% point, on fewer than about 60 "
                 "pages), paired by page; more pages would tell a smaller difference.</p>"
                 if len(models) > 1 else "")
    asks = "".join("<li><b>%s</b> (%s): %s</li>" % (
        _esc(m.label), _esc(os.path.basename(m.path)),
        {"task": "its %s task" % _esc(task), "prompt": "the prompt given with --prompt",
         "image.prompt": "its image.prompt"}[m.kind] +
        (": <q>%s</q>" % _esc(m.prompt) if m.prompt else ": no text, the picture alone")) for m in models)
    opts = os.environ.get("PINFER_OPTS")
    return """<table class=sum><tr><th>file</th><th>CER</th><th>F1</th><th>headers, footers kept</th>
<th>s/page</th><th>tokens</th><th>cut</th></tr>%s</table>
<p class=note>CER: character edit distance over the reference's length less any furniture it marks, a
page counting at most 1,
over the %d pages with a reference that every file read. F1: the words both hold, in any order, so a
high F1 with a high CER is the same words in another order.%s s/page: from the file loaded to the end
of its answer (the picture, prefill and decode), over %d pages. Cut: answers a cap or the context ended.
Both sides were made plain text first, so format is not counted (ocrscore.py).</p>
%s<p class=note>%s</p>
<details><summary>How each file was asked</summary><ul>%s</ul>%s</details>""" % (
        rows, len(summ["scored"]), _esc(furniture), len(summ["answered"]), pairs, _esc(refline), asks,
        "<p>PINFER_OPTS=%s reached every run.</p>" % _esc(opts) if opts else "")


def page_html(i, page, models, answers, scores, refs, marks, page_dir):
    ref_text, ref_src = refs[page.id]
    R, free = marks[page.id]
    tabs, panels = [], []
    for k, m in enumerate(models):
        s, rec = scores[page.id, m.key], scores[page.id, m.key]["rec"]
        A = s["plain"]
        head = "%s%s" % (_esc(m.label), " <b>%s</b>" % _num(s.get("cer")) if s.get("cer") is not None else "")
        tabs.append('<input type=radio name="p%d" id="p%d-%d"%s><label for="p%d-%d">%s</label>' % (
            i, i, k, " checked" if k == 0 else "", i, k, head))
        if A is None:
            body = "<p>No answer: %s</p>" % _esc(rec.get("error", "not read yet"))
        else:
            nums = []
            if s.get("cer") is not None:
                nums.append("CER %.3f, F1 %.3f (precision %.3f, recall %.3f)%s" % (
                    s["cer"], s["f1"], s["p"], s["r"], "" if s.get("kept") is None else
                    ", headers and footers kept %.2f" % s["kept"]))
            if rec.get("seconds") is not None:
                nums.append("%.1f s, %s tokens%s" % (rec["seconds"], rec.get("tokens", "?"),
                                                     "" if rec.get("finish") == "stop" else
                                                     ", the %s ended it" % rec.get("finish")))
            vs = s.get("vs", {})
            if vs:
                nums.append("against " + ", ".join("%s's answer %s" % (_esc(o.label), _num(vs[o.key]))
                                                   for o in models if o.key in vs))
            d = diff_html(A, R, free) if R else None
            body = ('<div class=nums>%s</div><pre class=w>%s</pre><pre class=s>%s</pre><pre class=d>%s</pre>'
                    % ("<br>".join(nums), _esc(answers[m.key][page.id][0]), _esc(A),
                       d if d is not None else "No reference to compare with: save this page's text "
                       "beside it as %s.ref.md or %s.txt." % (_esc(page.id), _esc(page.id))))
        panels.append("<div class=panel>%s</div>" % body)
    k = len(models)
    tabs.append('<input type=radio name="p%d" id="p%d-%d"><label for="p%d-%d">reference</label>' % (i, i, k, i, k))
    if ref_text is None:
        panels.append("<div class=panel><p>No reference: save this page's text beside it as "
                      "<code>%s.ref.md</code> or <code>%s.txt</code>, each header, footer and page "
                      "number between <code>&lt;furniture&gt;</code> and "
                      "<code>&lt;/furniture&gt;</code>.</p></div>" % (_esc(page.id), _esc(page.id)))
    else:
        nf = int(free.sum()) if free is not None else 0
        panels.append('<div class=panel><div class=nums>%s, %d characters as scored%s</div>'
                      '<pre class=w>%s</pre><pre class=s>%s</pre><pre class=d>%s</pre></div>' % (
                          _esc(ref_src), len(R) - nf,
                          ", and %d of headers, footers and page numbers, dimmed" % nf if nf else
                          ", headers, footers and page numbers not marked",
                          written(ref_text), dimmed(R, free), dimmed(R, free)))
    src = image_src(page.image, page_dir)
    return """<section class=page id="%s"><h2>%s <small>%s</small></h2><div class=cols>
<figure><img loading=lazy alt="%s" src="%s"></figure><div class=tabs>%s%s</div></div></section>""" % (
        _esc(page.id), _esc(page.id), _esc("reference: " + ref_src if ref_src else "no reference"),
        _esc(page.id), _esc(src), "".join(tabs), "".join(panels))


def write(path, pages, models, answers, scores, refs, marks, summ, task, refline):
    """report.html: `answers` maps a file's key and a page's id to (the
    answer as written, its run's numbers), `marks` a page's id to its
    reference as ocrscore.marked makes it, the rest as ocr-compare made them."""
    n = len(models) + 1
    tab_css = "".join(".tabs>input:nth-of-type(%d):checked~.panel:nth-of-type(%d){display:block}"
                      % (k, k) for k in range(1, n + 1))
    page_dir = os.path.dirname(os.path.abspath(path))
    body = "".join(page_html(i, p, models, answers, scores, refs, marks, page_dir)
                   for i, p in enumerate(pages))
    doc = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>OCR comparison</title>
<style>%s%s</style></head><body>
<input type=radio name=view id=v-w checked><input type=radio name=view id=v-s><input type=radio name=view id=v-d>
<header><h1>Which file reads these pages best</h1><p class=note>pinfer-tools ocr-compare, %s: %d pages, %d files,
task %s.</p>%s</header>
<div class=views><span class=mute>answers:</span><label for=v-w>as written</label><label for=v-s>as scored</label>
<label for=v-d>against the reference</label><span class=mute><del>struck</del>: in the reference, not the
answer; <ins>underlined</ins>: in the answer, not the reference; <span class=f>dimmed</span>: a header,
footer or page number the reference marks, which counts neither way</span></div>
<main>%s</main></body></html>
""" % (CSS, tab_css, datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), len(pages), len(models),
       _esc(task), summary_html(models, summ, refline, task), body)
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
