#!/usr/bin/env python3
"""`pinfer-tools ocr-compare`'s measuring, with no model: tools/pinfer_tools/
ocrscore.py, tests/ocrcompare/odbref.py and the command end to end.

    python3 tests/ocrcomparecheck.py            the checks, about 2 s
    python3 tests/ocrcomparecheck.py --golden   rewrite tests/ocrcompare/*.txt

tests/ocrcompare/*.md are real answers, unedited, and each .txt beside one is
what ocrscore.plain makes of it, read and checked by eye when it was written.
A change to the normalizer that moves one shows here as a diff to judge. They
come from the OCR bake-off and the layout trial (README, "Xiaomi-OCR-0,
measured on what it is for"): one olmOCR-bench table page (tables/0486cc2e...)
as LightOnOCR-3 transcribes it and as its grounding writes it, as OvisOCR3
writes it in Markdown and in its JSON layout (and at 2304 image tokens, with
a box and a label JSON turns away: the OCR page's run, examples/web/ocr.html),
and as Xiaomi-OCR-0 writes it with its OTSL rewritten as HTML by
core/otsl.c; one arXiv page (2503.02004_pg9) from LightOnOCR-3 ($ $) and
Xiaomi-OCR-0 (\\( \\) and \\[ \\]); and one OmniDocBench page in Chinese
(page-3f8eed58) from LightOnOCR-3's grounding, whose header and page number
the furniture checks mark in a reference made from it.

The command runs against a stand-in for pinfer, a script that answers from
files and prints the CLI's log lines, so the run loop, the cache, the scores,
scores.tsv and report.html are checked without an engine.
"""
import contextlib
import io
import json
import math
import os
import random
import re
import stat
import struct
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, os.path.join(HERE, "ocrcompare"))

from pinfer_tools import ocr_compare, ocrscore, pnf  # noqa: E402
import odbref  # noqa: E402

FIX = os.path.join(HERE, "ocrcompare")
bad = 0
checks = 0


def check(ok, what):
    global bad, checks
    checks += 1
    if not ok:
        bad += 1
        print("FAIL:", what)


def fixture(name):
    return open(os.path.join(FIX, name), encoding="utf-8").read()


# ------------------------------------------------- the normalizer, real ----

def goldens(write):
    names = sorted(n[:-3] for n in os.listdir(FIX) if n.endswith(".md"))
    for n in names:
        got = ocrscore.plain(fixture(n + ".md"))
        path = os.path.join(FIX, n + ".txt")
        if write:
            with open(path, "w", encoding="utf-8") as f:
                f.write(got + "\n")
            continue
        want = open(path, encoding="utf-8").read().rstrip("\n") if os.path.exists(path) else None
        check(got == want, "%s.md: plain text differs from %s.txt" % (n, n))
        left = re.findall(r"</?(?:td|th|tr|table|img|fcel|nl)\b|!\[|\*\*|\\\(|\\\[|\$|^#", got, re.M)
        check(not left, "%s.md: markup left in its plain text: %s" % (n, left[:5]))
    return names


def same_page():
    """One page in five forms comes out as one text."""
    P = {k: ocrscore.plain(fixture("tables-%s.md" % k))
         for k in ("lighton", "lighton-grounding", "ovis", "ovis-layout", "xiaomi")}
    check(P["ovis"] == P["ovis-layout"], "OvisOCR3's Markdown and its JSON layout differ as plain text")
    c = ocrscore.cer(P["lighton-grounding"], P["lighton"])
    check(c < 0.02, "LightOnOCR-3's grounding against its transcription: CER %.3f, not < 0.02" % c)
    for a in P:
        for b in P:
            if a != b:
                c = ocrscore.cer(P[a], P[b])
                check(c < 0.2, "tables %s against %s: CER %.3f, not < 0.2" % (a, b, c))
    check("Technical diagram" not in P["lighton-grounding"],
          "a picture's description in LightOnOCR-3's grounding was kept")
    check("Type Maks Belastning [kg] Nedbøjning [mm] FDA025-316 25 24" in P["xiaomi"],
          "Xiaomi-OCR-0's HTML table is not its cells' text row by row")
    m = ocrscore.cer(ocrscore.plain(fixture("math-xiaomi.md")), ocrscore.plain(fixture("math-lighton.md")))
    check(m < 0.01, "the arXiv page, \\( \\) against $ $: CER %.4f, not < 0.01" % m)
    zh = ocrscore.plain(fixture("zh-lighton-grounding.md"))
    check("2019年度会计报表注释(除特别注明外" in zh,
          "the Chinese page: a space beside a CJK character, or NFKC's parenthesis, kept")
    # OvisOCR3's layout of the table page at 2304 image tokens: a box with a
    # fullwidth comma (the 8th element) and a label it never closed (the
    # 25th), each read a field at a time, and the 26 others whole
    els = ocrscore.ovis_elements(fixture("tables-ovis-layout-2304.md"))
    loose = [(cat, content) for cat, content, lo in els if lo]
    check(len(els) == 28 and loose == [("text", "2 Top og bund kappe AISI 316L"),
                                       ("footer", "VIBRATIONS@IAC-NORDIC.DK\nWWW.IAC-NORDIC.DK")],
          "the 2304-token layout: %d elements, not 28; read a field at a time: %r" % (len(els), loose))
    o = ocrscore.plain(fixture("tables-ovis-layout-2304.md"))
    check("2 Top og bund kappe AISI 316L 3 Bund skrue" in o and "WWW.IAC-NORDIC.DK iac" in o
          and o.endswith("+45 36 77 88 00 105"),
          "the 2304-token layout's plain text stops short: ...%s" % o[-80:])
    c = ocrscore.cer(o, P["ovis-layout"])
    check(c < 0.02, "the 2304-token layout against the other: CER %.3f, not < 0.02" % c)


CASES = [
    ("# Title\n\nSome **bold**, *it* and `code`.", "Title Some bold, it and code."),
    ("Setext\n======\n\ntext\n\n---\n\n> quoted", "Setext text quoted"),
    ("- one\n- two\n  * three\n• four", "one two three four"),
    ("1. first\n2) second", "1. first 2) second"),              # a numbered list's numbers stay
    ("see [the notes](http://x.org/a_b) and ![a chart](fig_1.png) here", "see the notes and here"),
    ("<https://pinfer.dev/x>", "https://pinfer.dev/x"),
    ("<table><tr><th>a</th><td>b</td></tr><tr><td colspan=2>c</td></tr></table>", "a b c"),
    ("| a | b |\n|---|:-:|\n| c | d |", "a b c d"),
    ("H<sub>2</sub>O and x<sup>2</sup><br>next", "H2O and x2 next"),
    ("&amp; &lt;b&gt; &dollar;5", "& <b> $5"),
    ("<!-- note --> text <img src=\"images/bbox_1_2_3_4.jpg\" /> end", "text end"),
    ("\\(x _ {1}\\) and $x_{1}$ and \\[ x_{1} \\]", "x_{1} and x_{1} and x_{1}"),
    ("$\\alpha b$ against $\\alpha\\,b$ against $\\alpha~b$", "\\alpha b against \\alpha b against \\alpha b"),
    ("$$\n\\frac {a} {b} \\\\ c\n$$", "\\frac{a}{b}\\\\c"),
    ("costs $5 and $6, or \\$7", "costs $5 and $6, or $7"),
    ("snake\\_case and a\\*b", "snakecase and ab"),
    ("ﬁne x² ＡＢ", "fine x2 AB"),
    ("中文 汉字\n测试 ok", "中文汉字测试ok"),
    ("한국어 문장", "한국어 문장"),                                # Hangul keeps its spaces
    ("<fcel>a<fcel>b<nl><fcel>c<ecel><nl>", "a b c"),
    ("![title](1,2,3,4) # Head\n\n![image](5,6,7,8) a photo of a cat\n\n![text](1,1,2,2) Body\n"
     "![text+](1,2,3,4) goes on\n\n![formula](1,2,3,4) x ^ {2}", "Head Body goes on x^{2}"),
    ('[{"bbox": [1, 2, 3, 4], "category": "text", "content": "one"}, '
     '{"bbox": [1, 2, 3, 4], "category": "image", "content": "<img src=\\"a.jpg\\" />"}, '
     '{"bbox": [1, 2, 3, 4], "category": "display_formula", "content": "x _ 1"}, '
     '{"bbox": [1, 2, 3, 4], "category": "te', "one x_1"),            # cut short by the context
    ('```json\n[{"bbox": [1, 2, 3, 4], "category": "text", "content": "fenced"}]\n```', "fenced"),
    ('[\n    {\n        "bbox": [\n            74，242,\n            296,\n            256\n        ],\n'
     '        "category": "text",\n        "content": "2 Top og bund kappe"\n    },\n'
     '    {\n        "bbox": [118, 958, 352, 986],\n        "category": "footer\\",\n'
     '        "content": "WWW.IAC-NORDIC.DK"\n    },\n    {\n        "bbox": [905, 963, 942, 980],\n'
     '        "category": "number",\n        "content": "105"\n    }\n]',
     "2 Top og bund kappe WWW.IAC-NORDIC.DK 105"),                    # a box and a label not JSON
    ('[{"bbox": [1, 2, 3, 4], "category": "text", "content": "\\(b\\) and \\\\(c\\\\) \\u00e9"}]',
     "b and c é"),                                                    # an escape JSON has not got
    ('[{"category": "text", "content": "a \\ud800 b"}]', "a \ufffd b"),  # half a character
    ("a $\\$5 + \\$6$ fee", "a \\$5+\\$6 fee"),                       # escaped $ in a formula
    ("$a \\\\$ b", "a\\\\ b"),                                        # \\ then the closing $
    ('{"total": "5.00"}', '{"total": "5.00"}'),                       # a key-information answer
    ("[1] Introduction", "[1] Introduction"),
]


def rules():
    for text, want in CASES:
        got = ocrscore.plain(text)
        check(got == want, "plain(%r) = %r, not %r" % (text, got, want))


# ------------------------------------------------------------ measures ----

def slow_distance(a, b, free=None):
    """the plain DP, b's characters that free marks costing nothing to leave
    out or to read as another"""
    w = [0 if free is not None and free[j] else 1 for j in range(len(b))]
    prev = [sum(w[:j]) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + w[j - 1], prev[j - 1] + (ca != cb) * w[j - 1]))
        prev = cur
    return prev[-1]


def measures():
    D = ocrscore.distance
    for a, b, want in (("kitten", "sitting", 3), ("", "abc", 3), ("abc", "", 3), ("same", "same", 0),
                       ("flaw", "lawn", 2), ("intention", "execution", 5), ("naïve", "naive", 1),
                       ("中文", "中国", 1), ("ab", "ba", 2)):
        check(D(a, b) == want and D(b, a) == want, "distance(%r, %r) = %d, not %d" % (a, b, D(a, b), want))
    rng = random.Random(20261030)
    for _ in range(300):
        a = "".join(rng.choice("abcd ") for _ in range(rng.randint(0, 60)))
        b = "".join(rng.choice("abcd ") for _ in range(rng.randint(0, 60)))
        if D(a, b) != slow_distance(a, b):
            check(False, "distance(%r, %r) = %d, the plain DP says %d" % (a, b, D(a, b), slow_distance(a, b)))
            break
    # 10,000 characters: k deletions or k insertions spread through a page
    # cost exactly k (the length difference is k, and k edits make it)
    x = "".join(rng.choice("abcdefghij klmnopqrstuvwxyz.,") for _ in range(10000))
    cut = sorted(rng.sample(range(100, 9900), 50))
    y = "".join(c for i, c in enumerate(x) if i not in set(cut))
    z = list(x)
    for i in reversed(sorted(rng.sample(range(100, 9900), 40))):
        z.insert(i, "#")
    t0 = time.time()
    d1, d2 = D(x, y), D("".join(z), x)
    dt = time.time() - t0
    check(d1 == 50, "10,000 characters less 50 deletions: distance %d, not 50" % d1)
    check(d2 == 40, "10,000 characters and 40 insertions: distance %d, not 40" % d2)
    print("ocrcomparecheck: two 10,000-character distances in %.2f s" % dt)
    # one $ with no partner, before a line longer than any answer: the
    # single-$ rule reads on to the line's end once (it took 7 s for 40,000
    # characters when lazy runs stood either side of the first non-space)
    t0 = time.time()
    got = ocrscore.plain("price $" + "word " * 40000)
    dt = time.time() - t0
    check(dt < 0.5 and got.startswith("price $word word "),
          "one $ before a 200,000-character line: %.2f s, not < 0.5" % dt)
    print("ocrcomparecheck: one $ before a 200,000-character line in %.3f s" % dt)
    check(abs(ocrscore.cer("kitten", "sitting") - 3 / 7) < 1e-12, "cer(kitten, sitting) is not 3/7")
    check(ocrscore.cer("x", "") is None, "cer against an empty reference is not None")
    f, p, r = ocrscore.words_f1("the cat the hat", "the hat cat")
    check(abs(p - 0.75) < 1e-12 and r == 1.0 and abs(f - 6 / 7) < 1e-12,
          "words_f1: (%.4f, %.4f, %.4f), not (6/7, 3/4, 1)" % (f, p, r))
    f, _, _ = ocrscore.words_f1("c b a", "a b c")
    check(f == 1.0 and ocrscore.cer("c b a", "a b c") > 0, "words_f1 is not order-free")
    check(ocrscore.words("中文abc 12,5") == ["中", "文", "abc", "12", "5"], "words() of CJK and digits")
    check(ocrscore.words_f1("", "") == (1.0, 1.0, 1.0) and ocrscore.words_f1("a", "")[0] == 0.0,
          "words_f1 of empty texts")
    # the page-paired t, as tools/pinfer_tools/nllcmp.py and the bake-off's
    # score.py take it (the sum of the differences over its standard error)
    mean, se, t, n = ocrscore.paired([2, 3, 4], [1, 1, 1])
    check(n == 3 and mean == 2 and abs(se - 1 / math.sqrt(3)) < 1e-12 and abs(t - 2 * math.sqrt(3)) < 1e-12,
          "paired([2,3,4], [1,1,1]) = %r" % ((mean, se, t, n),))
    a = [rng.random() for _ in range(40)]
    b = [x + rng.gauss(0.05, 0.1) for x in a]
    c = [x - y for x, y in zip(a, b)]
    m = sum(c) / len(c)
    t_score = sum(c) / math.sqrt(len(c) / (len(c) - 1) * sum((x - m) ** 2 for x in c))
    check(abs(ocrscore.paired(a, b)[2] - t_score) < 1e-9, "paired t differs from score.py's")
    check(ocrscore.paired([1, 2], [1, 2])[2] == 0.0, "no difference does not give t 0")
    check(ocrscore.paired([2, 3], [1, 2])[2] == math.inf, "a constant difference does not give t inf")
    check(math.isnan(ocrscore.paired([1], [0])[2]), "one page gives a t")
    for n, want in ((1, math.inf), (2, 12.706), (3, 4.303), (11, 2.228), (31, 2.042), (60, 2.001), (500, 2.0)):
        check(abs(ocrscore.real_t(n) - want) < 1e-3 or ocrscore.real_t(n) == want,
              "real_t(%d) = %.4f, not %.3f" % (n, ocrscore.real_t(n), want))


# ---------------------------------------------------------- furniture ----

def furniture():
    """A reference's furniture: what marked() makes of it, the distance with
    it free against the plain DP, and an answer with it and one without
    scoring the same."""
    M = ocrscore.marked
    for text, want, body in (
            ("<furniture>Head</furniture>\n\nBody one.\n\n<furniture>7</furniture>",
             "FFFFF.........FF", "Body one."),
            ("Body.\n<furniture>Head</furniture>\n<furniture>Two</furniture>\nMore.",
             ".....FFFFFFFFF......", "Body. More."),
            ("<furniture>中国银行</furniture>\n\n2019年度\n\n<furniture>172</furniture>",
             "FFFF......FFF", "2019年度"),
            ("<!-- <furniture> in a comment is no mark --> Body", None, "Body")):
        text_, free = M(text)
        got = None if free is None else "".join("F" if f else "." for f in free)
        check(got == want and ocrscore._body(text_, free) == body,
              "marked(%r): %r and %r, not %r and %r" % (text, got, ocrscore._body(text_, free), want, body))
    rng = random.Random(1031)
    for k in range(600):
        a = "".join(rng.choice("ab c") for _ in range(rng.randint(0, 16)))
        b = "".join(rng.choice("ab c") for _ in range(rng.randint(0, 16)))
        free = [rng.random() < 0.3 for _ in b]
        got = ocrscore.distance(a, b, np.array(free, dtype=bool))
        if got != slow_distance(a, b, free):
            check(False, "distance(%r, %r, %s) = %d, the plain DP says %d"
                  % (a, b, free, got, slow_distance(a, b, free)))
            break
    # a common first character is not cut off where it is free: here the
    # answer's "a" is the body's, and the free one is left out for nothing
    check(ocrscore.distance("a", "aa", np.array([True, False])) == 0,
          "a free character at the head was cut off as if it counted")
    # an answer with the furniture and one without score alike, misread body
    # and all, and kept tells them apart
    R, free = M("<furniture>Annual Report 2019</furniture>\n\n# Results\n\nRevenue rose 5% to 12m."
                "\n\n<furniture>Page 7</furniture>\n")
    for slip in ("rose", "rise"):
        a = ocrscore.scores(ocrscore.plain("Annual Report 2019\n\nResults\n\nRevenue %s 5%% to 12m.\n\nPage 7"
                                           % slip), R, free)
        b = ocrscore.scores(ocrscore.plain("Results\n\nRevenue %s 5%% to 12m." % slip), R, free)
        check({k: a[k] for k in ("cer", "f1", "p", "r")} == {k: b[k] for k in ("cer", "f1", "p", "r")}
              and a["kept"] == 1.0 and b["kept"] == 0.0 and (a["cer"] > 0) == (slip == "rise"),
              "with the furniture and without, %r: %r against %r" % (slip, a, b))
    # the same on a real page, LightOnOCR-3's grounding of OmniDocBench's
    # page-3f8eed58: its header and page number marked in the reference made
    # from it, and the answer once with them and once without
    whole = fixture("zh-lighton-grounding.md")
    cut = ocrscore._GROUND.split(whole)                     # before, label, text, label, text, ...
    ref = "\n\n".join("<furniture>%s</furniture>" % t.strip() if label in ("header", "page_number")
                      else t.strip() for label, t in zip(cut[1::2], cut[2::2]))
    R, free = M(ref)
    without = "".join(b for b in re.split(r"(?m)^(?=!\[)", whole)
                      if not b.startswith(("![header]", "![page_number]")))
    slip = lambda t: t.replace("套期会计", "套其会计")
    a = ocrscore.scores(ocrscore.plain(slip(whole)), R, free)
    b = ocrscore.scores(ocrscore.plain(slip(without)), R, free)
    check(free is not None and int(free.sum()) == len("中国银行股份有限公司172") and a["cer"] > 0
          and abs(a["cer"] - b["cer"]) < 1e-12 and a["f1"] == b["f1"] and a["kept"] == 1.0
          and b["kept"] == 0.0,
          "page-3f8eed58 with its header and page number and without: %r against %r" % (a, b))
    # counted whole, as a reference that marks none is, the answer without
    # them pays for them
    c = ocrscore.scores(ocrscore.plain(slip(without)), ocrscore.plain(ocrscore.FURNITURE.sub(r"\1", ref)))
    check(c["cer"] > b["cer"] and c["kept"] is None,
          "counted whole, the header and page number left out cost nothing: %r" % c)
    f, p, r = ocrscore.words_f1("Annual Report Body text Page 7", "Annual Report Body text Page 7",
                                np.array([True] * 14 + [False] * 9 + [True] * 7))
    check((f, p, r) == (1.0, 1.0, 1.0), "words_f1 with the furniture written: %r" % ((f, p, r),))


# ------------------------------------------------------------- odbref ----

def converter():
    box = lambda y: [0, y, 10, y, 10, y + 5, 0, y + 5]
    page = {"page_info": {"image_path": "p.jpg"}, "extra": {"relation": [
        {"relation_type": "truncated", "source_anno_id": "t1", "target_anno_id": "t2"},
        {"relation_type": "parent_son", "source_anno_id": "f", "target_anno_id": "c"}]},
        "layout_dets": [
        {"anno_id": "b", "category_type": "text_block", "order": 2, "poly": box(20), "text": "second"},
        {"anno_id": "a", "category_type": "title", "order": 1, "poly": box(10), "text": "First"},
        {"anno_id": "h", "category_type": "header", "order": 0, "poly": box(0), "text": "Running head"},
        {"anno_id": "t2", "category_type": "text_block", "order": 6, "poly": box(60), "text": "on."},
        {"anno_id": "e", "category_type": "equation_isolated", "order": 4, "poly": box(40),
         "latex": "$$x^2$$"},
        {"anno_id": "t1", "category_type": "text_block", "order": 3, "poly": box(30), "text": "goes"},
        {"anno_id": "tb", "category_type": "table", "order": 5, "poly": box(50),
         "html": "<table><tr><td>1</td></tr></table>"},
        {"anno_id": "f", "category_type": "figure", "order": 7, "poly": box(70), "text": ""},
        {"anno_id": "c", "category_type": "figure_caption", "order": 8, "poly": box(80), "text": "Fig. 1"},
        {"anno_id": "n", "category_type": "page_footnote", "order": None, "poly": box(95), "text": "a note"},
        {"anno_id": "x", "category_type": "text_block", "order": 9, "poly": box(85), "text": "hidden",
         "ignore": True},
        {"anno_id": "pn", "category_type": "page_number", "order": 10, "poly": box(99), "text": "7"}]}
    want = ("<furniture>Running head</furniture>\n\nFirst\n\nsecond\n\ngoes on.\n\n$$x^2$$\n\n"
            "<table><tr><td>1</td></tr></table>\n\nFig. 1\n\na note\n\n<furniture>7</furniture>\n")
    got = odbref.reference(page)
    check(got == want, "odbref.reference: %r, not %r" % (got, want))


# ----------------------------------------------------- the command ----

ENGINE = r'''#!/usr/bin/env python3
# a stand-in for pinfer: the answer is FILE.answers/PAGE.md, the log lines are the CLI's
import os, sys
a = sys.argv[1:]
model, image = a[0], a[a.index("--image") + 1]
with open(os.path.join(os.path.dirname(model), "calls.log"), "a") as f:
    f.write(" ".join(a) + "\n")
page = os.path.splitext(os.path.basename(image))[0]
text = open(os.path.join(model[:-4] + ".answers", page + ".md"), encoding="utf-8").read()
sys.stderr.write("pinfer: %s ready in 0.0 s\n" % os.path.basename(model))
sys.stdout.write(text + "\n")
# p2 is cut short, by -n's cap for x and by its task's own for l: the CLI's two lines
if page == "p2" and os.path.basename(model) in ("x.pnf", "l.pnf"):
    sys.stderr.write("\n[length]\n" if model.endswith("x.pnf") else
                     "\n[length: 6144 tokens, the document task's cap; -n sets another]\n")
sys.stderr.write("\n[prefill 300 tok in 120 ms = 2500.0 tok/s | decode %d tok in %d ms = 100.0 tok/s]\n"
                 % (len(text) // 4, len(text) * 10 // 4))
'''


def png(path, w=4, h=6):
    raw = b"".join(b"\0" + b"\xff\xff\xff" * w for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def command():
    tasks = json.dumps([{"id": "document", "label": "Document", "input": "page", "out": "markdown",
                         "prompt": "Read the page."}])
    with tempfile.TemporaryDirectory() as tmp:
        pages, models = os.path.join(tmp, "pages"), os.path.join(tmp, "models")
        os.makedirs(pages)
        os.makedirs(models)
        engine = os.path.join(tmp, "engine")
        with open(engine, "w") as f:
            f.write(ENGINE)
        os.chmod(engine, os.stat(engine).st_mode | stat.S_IXUSR)
        png(os.path.join(pages, "p1.png"))
        png(os.path.join(pages, "p2.png"))
        with open(os.path.join(pages, "p1.ref.md"), "w", encoding="utf-8") as f:
            f.write(fixture("tables-ovis-layout.md"))
        answers = {"x": ("tables-xiaomi.md", "math-xiaomi.md"), "l": ("tables-lighton.md", "math-lighton.md"),
                   "o": ("tables-ovis.md", "math-xiaomi.md")}
        for key, (a1, a2) in answers.items():
            meta = {"ocr.tasks": tasks} if key != "o" else {}
            pnf.write_pnf(os.path.join(models, key + ".pnf"), "qwen35", "Fake-" + key, [], [], b"", meta=meta)
            os.makedirs(os.path.join(models, key + ".answers"))
            for page, src in (("p1", a1), ("p2", a2)):
                with open(os.path.join(models, key + ".answers", page + ".md"), "w", encoding="utf-8") as f:
                    f.write(fixture(src))
        out = os.path.join(tmp, "out")
        calls = os.path.join(models, "calls.log")

        def run(**kw):
            buf, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                code = ocr_compare.run(pages, [models], out, prompts=["o=Read it, please."],
                                       pinfer=engine, **kw)
            n = len(open(calls).read().splitlines()) if os.path.exists(calls) else 0
            return code, buf.getvalue(), err.getvalue(), n

        os.environ.pop("PINFER_OPTS", None)
        code, said, log, n = run()
        check(code == 0 and n == 6, "the first run: exit %d, %d engine calls, not 0 and 6" % (code, n))
        lines = open(calls).read().splitlines()
        check(all("--task document" in ln for ln in lines if "/x.pnf" in ln or "/l.pnf" in ln),
              "a file with ocr.tasks was not run with --task document")
        check(all("--file" in ln for ln in lines if "/o.pnf" in ln), "--prompt did not reach its file")
        rows = open(os.path.join(out, "scores.tsv"), encoding="utf-8").read().splitlines()
        check(len(rows) == 7 and rows[0].startswith("page\tfile\treference"), "scores.tsv: %d lines" % len(rows))
        table = [dict(zip(rows[0].split("\t"), r.split("\t"))) for r in rows[1:]]
        row = next(r for r in table if r["page"] == "p1" and r["file"] == "x")
        ref = ocrscore.plain(fixture("tables-ovis-layout.md"))
        want = ocrscore.cer(ocrscore.plain(fixture("tables-xiaomi.md")), ref)
        check(abs(float(row["cer"]) - want) < 1e-4 and row["reference"] == "your p1.ref.md"
              and row["tokens"] and row["finish"] == "stop", "scores.tsv, p1 and x: %r" % row)
        fin = {(r["page"], r["file"]): r["finish"] for r in table}
        check(fin["p2", "x"] == fin["p2", "l"] == "length" and fin["p2", "o"] == fin["p1", "l"] == "stop",
              "the finish read off the CLI's lines, [length] and a task's cap: %r" % fin)
        check("references: 1 from your files beside the pages; 1 without one" in said,
              "the summary's reference line: %s" % said)
        check(re.search(r"^Fake-o\s+0\.000\s+1\.000", said, re.M) is not None,
              "the file that wrote the reference's page does not score 0 and 1:\n" + said)
        check("how far apart the answers are" in said, "no agreement for the page without a reference")
        page = open(os.path.join(out, "report.html"), encoding="utf-8").read()
        check("data:image/" in page and not re.search(r"<script|<link|src=\"https?:", page),
              "report.html is not whole in one file")
        check(page.count("<section class=page") == 2, "report.html does not show both pages")
        code, said, log, n2 = run()
        check(code == 0 and n2 == n, "a second run called the engine %d times" % (n2 - n))
        with open(os.path.join(pages, "p2.txt"), "w", encoding="utf-8") as f:
            f.write(fixture("math-lighton.md"))
        code, said, log, n3 = run()
        check(n3 == n and "references: 2 from your files" in said and
              re.search(r"^Fake-l\s+\S+\s+\S+", said, re.M) is not None,
              "a reference added later: %d engine calls, summary:\n%s" % (n3 - n, said))
        # p1's reference again, its running headers, footers and page number
        # marked as furniture by OvisOCR3's own labels for them
        with open(os.path.join(pages, "p1.ref.md"), "w", encoding="utf-8") as f:
            f.write("\n\n".join("<furniture>%s</furniture>" % c if cat in ("header", "footer", "number") else c
                                for cat, c, _ in ocrscore.ovis_elements(fixture("tables-ovis-layout.md"))
                                if cat != "image" and c))
        code, said, log, n3b = run()
        rows = open(os.path.join(out, "scores.tsv"), encoding="utf-8").read().splitlines()
        table = {(r["page"], r["file"]): r for r in (dict(zip(rows[0].split("\t"), x.split("\t")))
                                                    for x in rows[1:])}
        o, x = table["p1", "o"], table["p1", "x"]
        page = open(os.path.join(out, "report.html"), encoding="utf-8").read()
        check(n3b == n and float(o["cer"]) == 0.0 and float(o["kept"]) == 1.0 and float(x["kept"]) < 0.5
              and int(o["furniture_chars"]) > 0 and table["p2", "o"]["kept"] == ""
              and re.search(r"^Fake-o\s+\S+\s+\S+\s+1\.00\s", said, re.M) is not None
              and "kept: how much of the running headers" in said
              and "on 1 page the reference marks none" in said and "<span class=f>" in page,
              "a reference marking its furniture: %d engine calls; p1, o: %r; x: %r; summary:\n%s"
              % (n3b - n, o, x, said))
        os.environ["PINFER_OPTS"] = "--image-tokens 2304"
        try:
            code, said, log, n4 = run()
            with open(engine, "a") as f:                 # rebuilt, under the same name
                f.write("# another build\n")
            code, said5, log5, n5 = run()
        finally:
            del os.environ["PINFER_OPTS"]
        check(n4 == n + 6 and "PINFER_OPTS='--image-tokens 2304'" in said
              and "came from other PINFER_OPTS:" in log,
              "new PINFER_OPTS: %d engine calls, not 6; said:\n%s" % (n4 - n, log))
        check(n5 == n4 + 6 and "came from another pinfer binary:" in log5,
              "a rebuilt pinfer: %d engine calls, not 6; said:\n%s" % (n5 - n4, log5))


POPPLER = {
    "pdfinfo": 'print("Title:          x\\nPages:          2\\nPage size:      595 x 842 pts")',
    # -png -scale-to N -f K -l K -singlefile PDF PREFIX writes PREFIX.png
    "pdftoppm": 'import sys; open(sys.argv[-1] + ".png", "wb").write(open(%r, "rb").read()); '
                'open(sys.argv[-1] + ".args", "w").write(" ".join(sys.argv[1:]))',
    # page 1 has a text layer, page 2 is a scan's: nothing
    "pdftotext": 'import sys; a = sys.argv[1:]; '
                 'print("The PDF\'s own text, page one." if a[a.index("-f") + 1] == "1" else "")',
}


def pdfs():
    """A PDF's pages through stand-ins for poppler's tools: their names, how
    they are rendered, and the text layer as a reference."""
    with tempfile.TemporaryDirectory() as tmp:
        bindir, pages, out = (os.path.join(tmp, d) for d in ("bin", "pages", "out"))
        for d in (bindir, pages, out):
            os.makedirs(d)
        png(os.path.join(tmp, "page.png"))
        for name, body in POPPLER.items():
            path = os.path.join(bindir, name)
            with open(path, "w") as f:
                f.write("#!%s\n%s\n" % (sys.executable, body % os.path.join(tmp, "page.png")
                                          if "%r" in body else body))
            os.chmod(path, 0o755)
        open(os.path.join(pages, "doc.pdf"), "wb").write(b"%PDF-1.4\n")
        old = os.environ["PATH"]
        os.environ["PATH"] = bindir + os.pathsep + old
        try:
            got = ocr_compare.find_pages(pages, out)
            rendered = os.path.join(out, "pages")
            check([p.id for p in got] == ["doc.p1", "doc.p2"] and
                  all(os.path.exists(p.image) for p in got), "a PDF's pages: %r" % [p.id for p in got])
            args = open(os.path.join(rendered, "doc.p2.args")).read().split()
            check(args[:7] == ["-png", "-scale-to", "2048", "-f", "2", "-l", "2"] and "-singlefile" in args,
                  "pdftoppm was asked %r" % args)
            text, src = ocr_compare.reference(got[0], pages, rendered)
            check(src == "the PDF's text layer" and "own text, page one" in text,
                  "page 1's reference: %r, %r" % (src, text))
            check(ocr_compare.reference(got[1], pages, rendered) == (None, None),
                  "a page with an empty text layer has a reference")
            with open(os.path.join(pages, "doc.p1.ref.md"), "w") as f:
                f.write("mine")
            check(ocr_compare.reference(got[0], pages, rendered) == ("mine", "your doc.p1.ref.md"),
                  "your own text does not come before the PDF's")
        finally:
            os.environ["PATH"] = old


def drafts():
    """--reference-url against a stub of an OpenAI-compatible endpoint on
    127.0.0.1: what is sent, and the draft saved and read back as one."""
    import http.server
    import threading
    import urllib.request
    got = {}

    class Endpoint(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            got["path"], got["auth"] = self.path, self.headers.get("Authorization")
            got["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = json.dumps({"choices": [{"message": {"role": "assistant",
                                                         "content": "# Drafted\n\ntext"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Endpoint)        # an ephemeral port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # straight to the stub, whatever proxy the environment names
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            png(os.path.join(tmp, "p.png"))
            page = ocr_compare.Page("p", os.path.join(tmp, "p.png"), os.path.join(tmp, "p.png"))
            os.environ["OCR_COMPARE_CHECK_KEY"] = "sk-check"
            path = ocr_compare.draft(page, tmp, "http://127.0.0.1:%d/v1" % srv.server_port, "big-model",
                                     "OCR_COMPARE_CHECK_KEY")
            parts = got.get("body", {}).get("messages", [{}])[0].get("content", [])
            check(got.get("path") == "/v1/chat/completions" and got.get("auth") == "Bearer sk-check"
                  and got["body"].get("model") == "big-model" and got["body"].get("temperature") == 0
                  and parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
                  and parts[1]["text"] == ocr_compare.DRAFT_PROMPT, "the draft request: %r" % got)
            text, src = ocr_compare.reference(page, tmp, tmp)
            check(path and src == "draft by big-model" and ocrscore.plain(text) == "Drafted text",
                  "the draft read back: %r, %r" % (src, text))
            line = ocr_compare.ref_line([page], {"p": (text, src)})
            check("agreement with that model, its mistakes included" in line, "the draft's warning: " + line)
    finally:
        os.environ.pop("OCR_COMPARE_CHECK_KEY", None)
        srv.shutdown()
        urllib.request.install_opener(None)


def report_diff():
    from pinfer_tools import ocrreport
    for ans, ref, want in (("a b x d", "a b c d", "a b <del>c</del> <ins>x</ins> d"),
                           ("中文好", "中国好", "中<del>国</del><ins>文</ins>好"),
                           ("x <b>", "x", "x <ins>&lt;b&gt;</ins>")):
        got = ocrreport.diff_html(ans, ref)
        check(got == want, "diff_html(%r, %r) = %r, not %r" % (ans, ref, got, want))
    # the reference's furniture dimmed, written or not, never an error
    R, free = ocrscore.marked("<furniture>Head</furniture>\n\nbody text\n\n<furniture>7</furniture>")
    for ans, want in (("Head body text 7", "<span class=f>Head</span> body text <span class=f>7</span>"),
                      ("body test", '<del class=f>Head</del> body <del>text</del> <del class=f>7</del> '
                                    '<ins>test</ins>')):
        got = ocrreport.diff_html(ans, R, free)
        check(got == want, "diff_html(%r) with furniture = %r, not %r" % (ans, got, want))


def main():
    write = "--golden" in sys.argv[1:]
    t0 = time.time()
    names = goldens(write)
    if write:
        print("ocrcomparecheck: wrote %d plain texts in %s" % (len(names), FIX))
        return 0
    same_page()
    rules()
    measures()
    furniture()
    converter()
    pdfs()
    drafts()
    report_diff()
    command()
    print("ocrcomparecheck: %d of %d checks pass (%d answers, %d rules) in %.1f s"
          % (checks - bad, checks, len(names), len(CASES), time.time() - t0))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
