"""ocrscore: how far an OCR answer is from a page's text.

The measuring half of `pinfer-tools ocr-compare`, kept apart from running the
models so it can be read and tested on its own:

    plain(text)                  an answer or a reference as plain text
    marked(text)                 a reference as plain text, and its furniture
    distance(a, b, free)         Levenshtein, in characters, b's furniture free
    cer(answer, ref, free)       that distance over the length of ref's body
    words_f1(answer, ref, free)  the words both hold, in any order: (f1, p, r)
    kept(answer, ref, free)      how much of ref's furniture the answer wrote
    scores(answer, ref, free)    the four at once
    paired(a, b)                 the page-paired difference: (mean, se, t, n)

Format is not reading. The three OCR files write one page three ways:
Xiaomi-OCR-0 its formulas between \\( \\) and its tables as HTML rewritten
from OTSL, LightOnOCR-3 its formulas between $ $ and bold where the page is
bold, OvisOCR3 a picture as an <img> tag; and the reference may be someone's
plain text. So both sides go to plain text before anything is counted:

  1. A layout answer becomes its blocks' text in their order: LightOnOCR-3's
     grounding (each block opens with ![label](x0,y0,x1,y1)) and OvisOCR3's
     JSON array of {"bbox", "category", "content"}, read an element at a
     time so that one written wrong costs only itself. A picture's block is
     dropped, since its text is the model's description, not the page's.
  2. LaTeX is kept as written, without its delimiters ($ $, $$ $$, \\( \\),
     \\[ \\]) and without the whitespace TeX ignores in math, so `\\chi_ {2, 4}`
     and `\\chi_{2,4}` are one formula (a space a control word needs before a
     letter stays). Everything below leaves it alone.
  3. Markdown markup goes: headings, emphasis, bullets, quotes, rules, code
     marks, a link's address and a picture whole. A numbered list keeps its
     numbers, which are the page's text.
  4. HTML goes, a table down to its cells' text row by row, a picture whole,
     and entities become their characters; OTSL's cell tags the same way.
  5. Unicode NFKC (the ligature fi, fullwidth forms, a superscript two are
     the letters and digits they look like), then every run of white space
     is one space, and none is kept beside a CJK character, where a line
     break in the middle of a sentence is not a word boundary.

Then CER is the standard OCR measure, case and punctuation counted; it can
pass 1 when an answer runs on. The word F1 counts the same words (runs of
letters and digits, each CJK character one) wherever they are, so a page read
right in another order keeps its F1 and loses its CER: the two together tell
a reading-order difference from a misreading.

A page's furniture, its running header, footer and page number, is where
the files differ by instruction rather than by reading: Xiaomi-OCR-0's
Document prompt asks it to leave headers and footers out, and LightOnOCR-3
and OvisOCR3 write everything. A reference that counted them would charge
Xiaomi-OCR-0 for doing as asked, and one that left them out would charge
the other two. So a reference may mark each between <furniture> and
</furniture> (marked), and a marked character costs nothing, left out or
read as anything. CER is then over the body alone; F1's recall is over the
body's words, and its precision leaves out an answer's words that only the
furniture accounts for; and how much of the furniture a file wrote is its
own measure, kept. A reference that marks none is counted whole.
"""
from __future__ import annotations

import html
import json
import math
import re
import unicodedata
from collections import Counter

import numpy as np

# ------------------------------------------------------------ layouts ----

# LightOnOCR-3's grounding: a block opens at a line start with its label and
# its box on 0-1000, its text after it there and on the lines below; a + on
# the label continues the block before (tools/ground.py in the bake-off).
_GROUND = re.compile(r"^!\[([A-Za-z_]+)\+?\]\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)[ \t]*",
                     re.M)
# Labels whose text describes a picture (LightOn's image and chart, Ovis's
# image, chart and seal) rather than being on the page.
_PICTURE = {"image", "chart", "figure", "seal", "header_image", "footer_image"}


def _delimit(formula):
    """A layout block's formula, between $$ $$ unless it already has delimiters,
    so step 2 reads it as math."""
    s = formula.strip()
    return s if s[:1] == "$" or s[:2] in ("\\[", "\\(") else "$$\n%s\n$$" % s


def grounding(text):
    """LightOnOCR-3's grounding answer as its blocks' text, or None when the
    text has no block marker."""
    ms = list(_GROUND.finditer(text))
    if not ms:
        return None
    parts = [text[:ms[0].start()]]
    for m, end in zip(ms, [n.start() for n in ms[1:]] + [len(text)]):
        label, body = m.group(1).lower(), text[m.end():end]
        if label in _PICTURE:
            continue
        parts.append(_delimit(body) if label == "formula" and body.strip() else body)
    return "\n\n".join(parts)


# OvisOCR3's JSON is not always JSON. On olmOCR-bench's tables page
# 0486cc2e at 2304 image tokens (tests/ocrcompare/tables-ovis-layout-2304.md)
# it wrote one box as [74，242, 296, 256], a fullwidth comma, and one label
# as "footer\", a string it never closed. A reader that stops at the first
# element JSON turns away keeps 7 of that page's 28 elements; read an element
# at a time, with a newline ending any string (JSON's strings hold none, and
# Ovis writes one value to a line), and the two it wrote wrong read a field
# at a time, it keeps all 28, as the web page (examples/web/ocr.html) and the
# bake-off's scorer read it.
_CATEGORY = re.compile(r'"category"\s*:\s*"([^"\\\n]*)')
_CONTENT = re.compile(r'"content"\s*:\s*"((?:[^"\\\n]|\\[^\n])*)')
_ESCAPE_PAIR = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})?')
_SURROGATE = re.compile("[\ud800-\udfff]")


def _elements(s):
    """The text of each {...} at the top of the array s, in order. The
    array's own ] ends it, and an element the cap cut off never closes."""
    depth, start, instr, esc = 0, -1, False, False
    for i in range(1, len(s)):
        c = s[i]
        if c == "\n":
            instr = esc = False
        elif instr:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                instr = False
        elif c == '"':
            instr = True
        elif c == "{":
            if not depth:
                start = i
            depth += 1
        elif c == "}" and depth:
            depth -= 1
            if not depth:
                yield s[start:i + 1]
        elif c == "]" and not depth:
            return


def _unjson(body):
    """A JSON string's insides as text; an escape JSON has not got (LaTeX's
    \\( in a model's content) is kept as written."""
    kept = _ESCAPE_PAIR.sub(lambda m: m.group(0) if m.group(1) else "\\\\", body)
    try:
        return json.loads('"%s"' % kept, strict=False)
    except ValueError:
        return body


def ovis_elements(text):
    """OvisOCR3's layout answer as [(category, content, loose)] in its order,
    content None where there is none and loose where JSON turned the element
    away and its fields were read one at a time; None when the text is not
    such an array (no element of it has a category)."""
    s = text.strip()
    if s.startswith("```"):                         # a ```json fence around it
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    s = s.strip()
    if not s.startswith("["):
        return None
    out = []
    for t in _elements(s):
        try:
            o = json.loads(t, strict=False)
            cat, content, loose = o.get("category"), o.get("content"), False
        except ValueError:
            c, x = _CATEGORY.search(t), _CONTENT.search(t)
            cat, content, loose = c and c.group(1), x and _unjson(x.group(1)), True
        if isinstance(content, str):                # a lone \ud800 is no character
            content = _SURROGATE.sub("\ufffd", content)
        out.append((cat, content, loose))
    return out if any(cat is not None for cat, _, _ in out) else None


def ovis_json(text):
    """OvisOCR3's layout answer, a JSON array of {"bbox", "category", "content"}
    in reading order, as its contents' text; an answer the context cut short
    keeps the elements it finished. None when the text is not such an array."""
    els = ovis_elements(text)
    if els is None:
        return None
    out = []
    for cat, content, _ in els:
        cat = str(cat or "").lower()
        if cat in _PICTURE or not isinstance(content, str) or not content.strip():
            continue
        formula = "formula" in cat and cat != "formula_number"
        out.append(_delimit(content) if formula else content)
    return "\n\n".join(out)


# --------------------------------------------------------------- math ----

# $$ $$, \[ \] and \( \) may span lines; a single $ pairs within a line, and
# not where the closing one runs into a digit, so "$5 and $6" stays prices.
# A $ escaped as \$ is the character, outside a formula and in one; a formula
# holds no bare $, and something besides white space. Its content is read as
# escape pairs and other characters, one run with one way to match each
# character. Lazy runs either side of its first non-space, as it was first
# written, made one $ before a long line quadratic: 1.9 s for a line of
# 20,000 characters and 7.0 s for 40,000, where an answer at the 6,144-token
# cap is about 25,000. Now 200,000 take 0.04 s (tests/ocrcomparecheck.py).
_MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)"
                   r"|(?<![\\$])\$(?!\$)[^\S\n]*((?:[^$\\\s]|\\[^\n])(?:[^$\\\n]|\\[^\n])*?)\$(?!\d)",
                   re.S)
# TeX's spacing commands are white space too; \\ (a row break) is not one
_TEX_SPACE = re.compile(r"(\\\\)|\\[,;:!> ]|\\q?quad(?![A-Za-z])|~")
# the one space math keeps: a control word's end before a letter (\alpha b)
_NEEDED = re.compile(r"(\\[A-Za-z]+)\s+(?=[A-Za-z])")
_HOLD = re.compile("\ue000(\\d+)\ue001")      # where a formula waits, steps 3-4


def math_text(tex):
    """A formula as written, less the white space TeX ignores in math."""
    tex = _TEX_SPACE.sub(lambda m: m.group(1) or " ", tex)
    tex = _NEEDED.sub(lambda m: m.group(1) + "\0", tex)
    return re.sub(r"\s+", "", tex).replace("\0", " ")


# ------------------------------------------------------ markdown, html ----

_COMMENT = re.compile(r"<!--.*?(?:-->|$)", re.S)
_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
_LINK = re.compile(r"\[([^\]\n]*)\]\([^)\n]*\)")
_AUTOLINK = re.compile(r"<((?:https?|ftp|mailto):[^>\s]+)>", re.I)
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_RULE = re.compile(r"^\s*([-=*_])(?:\s*\1){2,}\s*$")          # ---, ***, a setext line
_QUOTE = re.compile(r"^\s*(?:>\s?)+")
_HEADING = re.compile(r"^\s{0,3}#{1,6}(?=\s|$)\s*")
_BULLET = re.compile(r"^\s*[-+*\u2022\u25e6\u25aa\u2023\u25cf\u25cb\u25a0\u25a1\u25ba\u27a2"
                     r"\u2713\u2714\u25b8\u2013\u2014]\s+")
_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")                 # CommonMark's escapable set
_MARKS = re.compile(r"[*_`]+|~~")

_TAG = re.compile(r"</?([A-Za-z][A-Za-z0-9]*)\b[^<>]*?/?>")
# tags inside a word (H<sub>2</sub>O is one word) and tags between words;
# OTSL's cell tags are cells, and a tag not named here is text
_INLINE = set("a abbr b bdi bdo big cite code del dfn em font i ins kbd mark q rp rt ruby "
              "s samp small span strike strong sub sup time tt u var wbr".split())
_BLOCK = set("address article aside blockquote body br caption center col colgroup dd "
             "details div dl dt fieldset figcaption figure footer form h1 h2 h3 h4 h5 h6 "
             "head header hr html img li main nav ol p pre section summary table tbody td "
             "tfoot th thead tr ul fcel ecel lcel ucel xcel ched rhed srow nl furniture".split())


def _tag(m):
    name = m.group(1).lower()
    return "" if name in _INLINE else " " if name in _BLOCK else m.group(0)


def _markdown_lines(text):
    out = []
    for line in text.split("\n"):
        if _FENCE.match(line) or _RULE.match(line):
            continue
        if "|" in line and "-" in line and not line.strip(" \t|:-"):
            continue                                  # a pipe table's |---|:--:| row
        line = _QUOTE.sub("", line)
        line = _HEADING.sub("", line)
        out.append(_BULLET.sub("", line))
    return "\n".join(out)


# ------------------------------------------------------------- plain ----

# Han, kana, bopomofo and CJK punctuation; Hangul is left out, since Korean
# puts spaces between its words
_CJK = ("\u2e80-\u2fdf\u3001-\u303f\u3040-\u30ff\u3100-\u312f\u31a0-\u31ff"
        "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f")
_CJK_SPACE = re.compile(r" (?=[%s])|(?<=[%s]) " % (_CJK, _CJK))
_WORD = re.compile(r"[%s]|(?:(?![%s])[^\W_])+" % (_CJK, _CJK))


def plain(text):
    """An answer or a reference as the plain text that is scored."""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = _COMMENT.sub(" ", t)
    for layout in (grounding, ovis_json):
        blocks = layout(t)
        if blocks is not None:
            t = _COMMENT.sub(" ", blocks)
            break
    held = []

    def hold(m):
        tex = next(g for g in m.groups() if g is not None)
        held.append(math_text(html.unescape(tex)))   # a table cell's &lt; is <
        return "\ue000%d\ue001" % (len(held) - 1)

    t = _MATH.sub(hold, t)
    t = _IMAGE.sub(" ", t)
    t = _LINK.sub(r"\1", t)
    t = _AUTOLINK.sub(r"\1", t)
    t = _markdown_lines(t)
    t = _ESCAPE.sub(r"\1", t)
    t = _MARKS.sub("", t).replace("|", " ")
    t = _TAG.sub(_tag, t)
    t = html.unescape(t)
    t = _HOLD.sub(lambda m: " %s " % held[int(m.group(1))], t)
    t = unicodedata.normalize("NFKC", t)
    t = " ".join(t.split())
    return _CJK_SPACE.sub("", t)


def words(text):
    """The words of a plain text: runs of letters and digits, each CJK
    character one."""
    return _WORD.findall(text)


# ---------------------------------------------------------- furniture ----

FURNITURE = re.compile(r"<furniture>(.*?)</furniture>", re.S | re.I)
_IS_CJK = re.compile("[%s]" % _CJK)


def marked(text):
    """A reference as (the plain text that is scored, the mask of its
    furniture's characters), the mask None when it marks none. Each part
    between <furniture> and </furniture> is made plain on its own, and it
    takes one of the spaces that join it to the body, the one before it
    once the body has begun and else the one after it, so that the
    characters it leaves unmarked are the text an answer without the
    furniture would be."""
    text = _COMMENT.sub(" ", text.replace("\r\n", "\n").replace("\r", "\n"))
    parts, at = [], 0
    for m in FURNITURE.finditer(text):
        parts += [(False, text[at:m.start()]), (True, m.group(1))]
        at = m.end()
    if not parts:
        return plain(text), None
    parts.append((False, text[at:]))
    out, free, body, lead = [], [], False, False
    for fur, part in parts:
        p = plain(part)
        if not p:
            continue
        if out and not (_IS_CJK.match(out[-1][-1]) or _IS_CJK.match(p[0])):
            out.append(" ")
            free.append((fur and body) or lead)
        out.append(p)
        free += [fur] * len(p)
        lead, body = fur and not body, body or not fur
    free = np.array(free, dtype=bool)
    return "".join(out), free if free.any() else None


def _body(ref, free):
    return ref if free is None else "".join(c for c, f in zip(ref, free) if not f)


# ---------------------------------------------------------- measuring ----

def _codes(s):
    return np.frombuffer(s.encode("utf-32-le"), dtype="<u4")


def distance(a, b, free=None):
    """Levenshtein distance from a to b, in characters. free, a mask over b
    (marked), names b's characters that cost nothing whether a leaves them
    out or reads them as something else; a character a has and b lacks
    costs 1 wherever it falls. So marked furniture stands for at most its
    own length of a's text, and only in its own place: a page number marked
    at the page's end cannot excuse a number misread in its body.

    One row of the table at a time in numpy, the shorter string down the side
    so that Python loops once per character of it: a substitution or a step
    down from the row above, then a step along the row, cur[j] = min(cur[j],
    cur[j-1] + c[j]), which is a running minimum of cur[j] - C[j] with C,
    the steps' running sum, added back. Two 10,000-character pages take a
    fraction of a second. The common head and tail cost nothing and are most
    of two close readings, so they are cut off first, as far as b's
    characters there count: a free one may be worth more read elsewhere."""
    if a == b:
        return 0
    x, y = _codes(a), _codes(b)
    w = np.ones(len(y), dtype=np.int64) if free is None else (~np.asarray(free, bool)).astype(np.int64)
    n = min(len(x), len(y))
    stop = np.flatnonzero((x[:n] != y[:n]) | (w[:n] == 0))
    head = int(stop[0]) if len(stop) else n
    x, y, w = x[head:], y[head:], w[head:]
    n = min(len(x), len(y))
    stop = np.flatnonzero((x[len(x) - n:][::-1] != y[len(y) - n:][::-1]) | (w[len(w) - n:][::-1] == 0))
    tail = int(stop[0]) if len(stop) else n
    x, y, w = x[:len(x) - tail], y[:len(y) - tail], w[:len(w) - tail]
    if not len(x):
        return int(w.sum())
    if not len(y):
        return len(x)
    if len(y) <= len(x):
        # b down the side: each row is one of b's characters, at its own cost
        C = np.arange(len(x) + 1, dtype=np.int64)
        prev, cur = C.copy(), np.empty_like(C)
        for c, wc in zip(y.tolist(), w.tolist()):
            if wc:
                np.minimum(prev[:-1] + (x != c), prev[1:] + 1, out=cur[1:])
            else:
                np.minimum(prev[:-1], prev[1:], out=cur[1:])
            cur[0] = prev[0] + wc
            np.minimum.accumulate(cur - C, out=cur)
            cur += C
            prev, cur = cur, prev
    else:
        # a down the side: b's costs run along each row
        C = np.concatenate(([0], np.cumsum(w)))
        prev, cur = C.copy(), np.empty_like(C)
        counts = w.astype(bool)
        for i, c in enumerate(x.tolist(), 1):
            np.minimum(prev[:-1] + ((y != c) & counts), prev[1:] + 1, out=cur[1:])
            cur[0] = i
            np.minimum.accumulate(cur - C, out=cur)
            cur += C
            prev, cur = cur, prev
    return int(prev[-1])


def cer(answer, ref, free=None):
    """Character error rate of a plain answer against a plain reference,
    over the reference's body: what free does not mark. None when there is
    no body."""
    n = len(ref) - (int(free.sum()) if free is not None else 0)
    return distance(answer, ref, free) / n if n else None


def words_f1(answer, ref, free=None):
    """(F1, precision, recall) of the answer's words against the reference's,
    each word counted as often as it occurs, in any order. Where free marks
    furniture, recall is over the body's words, and precision leaves out the
    answer's words beyond the body's that the furniture's words account for."""
    a = Counter(words(answer))
    if free is None:
        r, fw = Counter(words(ref)), Counter()
    else:
        r = Counter(words("".join(" " if f else c for c, f in zip(ref, free))))
        fw = Counter(words("".join(c if f else " " for c, f in zip(ref, free))))
    na = sum(a.values()) - sum(((a - r) & fw).values())
    nr = sum(r.values())
    if not na and not nr:
        return 1.0, 1.0, 1.0
    both = sum((a & r).values())
    p, rc = (both / na if na else 0.0), (both / nr if nr else 0.0)
    return (2 * p * rc / (p + rc) if p + rc else 0.0), p, rc


def kept(answer, ref, free, d=None):
    """How much of a reference's furniture the answer wrote, 0 to 1: the
    distance to the body alone less the distance with the furniture free
    (d, when it is known), over the furniture's length. Furniture the answer
    wrote costs one a character only against the body alone, and furniture
    it left out costs nothing either way. None where free marks none."""
    if free is None or not free.any():
        return None
    if d is None:
        d = distance(answer, ref, free)
    return min(1.0, max(0.0, (distance(answer, _body(ref, free)) - d) / int(free.sum())))


def scores(answer, ref, free=None):
    """One answer against one reference: {cer, f1, p, r, kept}, kept None
    where the reference marks no furniture; None when it has no body."""
    n = len(ref) - (int(free.sum()) if free is not None else 0)
    if not n:
        return None
    d = distance(answer, ref, free)
    f1, p, r = words_f1(answer, ref, free)
    return {"cer": d / n, "f1": f1, "p": p, "r": r, "kept": kept(answer, ref, free, d)}


# Student's t, its two-sided 5% point for 1 to 30 degrees of freedom
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def real_t(n):
    """The |t| a difference over n pages has to pass to be called real.

    The rule is |t| >= 2, which is a 5% chance with pages enough. A user
    scores the few pages they have the text for, and over few pages t
    spreads wider: n - 1 degrees of freedom put its 5% point at 12.7 for 2
    pages, 4.30 for 3, 2.26 for 10 and 2.09 for 20, and at 2 only from about
    60. So it is the larger of 2 and that point (past 30 degrees of freedom,
    the Cornish-Fisher series, within 0.001 of it)."""
    df = n - 1
    if df < 1:
        return math.inf
    if df <= len(_T975):
        return max(2.0, _T975[df - 1])
    z = 1.959964
    return max(2.0, z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2))


def paired(a, b):
    """The mean of a[i] - b[i] over pages, its standard error with the page
    as the unit, its t, and the number of pages. A difference is called real
    when |t| passes real_t(n). One page has no spread, so its se and t are
    nan; a spread of zero gives t 0 for no difference and an infinite t for a
    constant one."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    mean = float(d.mean()) if n else math.nan
    if n < 2:
        return mean, math.nan, math.nan, n
    se = float(d.std(ddof=1)) / math.sqrt(n)
    t = mean / se if se > 0 else 0.0 if mean == 0 else math.copysign(math.inf, mean)
    return mean, se, t, n
