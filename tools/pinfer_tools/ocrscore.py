"""ocrscore: how far an OCR answer is from a page's text.

The measuring half of `pinfer-tools ocrbench`, kept apart from running the
models so it can be read and tested on its own:

    plain(text)            an answer or a reference as plain text
    distance(a, b)         Levenshtein, in characters
    cer(answer, ref)       that distance over the reference's length
    words_f1(answer, ref)  the words both hold, in any order: (f1, p, r)
    paired(a, b)           the page-paired difference: (mean, se, t, n)

Format is not reading. The three OCR files write one page three ways:
Xiaomi-OCR-0 its formulas between \\( \\) and its tables as HTML rewritten
from OTSL, LightOnOCR-3 its formulas between $ $ and bold where the page is
bold, OvisOCR3 a picture as an <img> tag; and the reference may be someone's
plain text. So both sides go to plain text before anything is counted:

  1. A layout answer becomes its blocks' text in their order: LightOnOCR-3's
     grounding (each block opens with ![label](x0,y0,x1,y1)) and OvisOCR3's
     JSON array of {"bbox", "category", "content"}. A picture's block is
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


def ovis_json(text):
    """OvisOCR3's layout answer, a JSON array of {"bbox", "category", "content"}
    in reading order, as its contents' text; an answer the context cut short
    keeps the elements it finished. None when the text is not such an array."""
    s = text.strip()
    if s.startswith("```"):                         # a ```json fence around it
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    s = s.strip()
    if not s.startswith("["):
        return None
    dec, out, i, n = json.JSONDecoder(), [], 1, 0
    while True:
        while i < len(s) and s[i] in " \t\r\n,":
            i += 1
        if i >= len(s) or s[i] == "]":
            break
        try:
            o, i = dec.raw_decode(s, i)
        except ValueError:
            break
        if not isinstance(o, dict) or "category" not in o:
            return None
        n += 1
        cat, content = str(o.get("category", "")).lower(), o.get("content", "")
        if cat in _PICTURE or not isinstance(content, str) or not content.strip():
            continue
        formula = "formula" in cat and cat != "formula_number"
        out.append(_delimit(content) if formula else content)
    return "\n\n".join(out) if n else None


# --------------------------------------------------------------- math ----

# $$ $$, \[ \] and \( \) may span lines; a single $ pairs within a line, and
# not where the closing one runs into a digit, so "$5 and $6" stays prices.
# A $ escaped as \$ is the character.
_MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)"
                   r"|(?<![\\$])\$(?!\$)([^$\n]*?\S[^$\n]*?)(?<!\\)\$(?!\d)", re.S)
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
             "tfoot th thead tr ul fcel ecel lcel ucel xcel ched rhed srow nl".split())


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


# ---------------------------------------------------------- measuring ----

def _codes(s):
    return np.frombuffer(s.encode("utf-32-le"), dtype="<u4")


def distance(a, b):
    """Levenshtein distance between two strings, in characters.

    One row of the table at a time in numpy, the shorter string down the side
    so that Python loops once per character of it: a substitution or a
    deletion from the row above, then insertion, cur[j] = min(cur[j],
    cur[j-1] + 1), which is a running minimum of cur[j] - j with j added
    back. Two 10,000-character pages take a fraction of a second. The common
    head and tail cost nothing and are most of two close readings, so they
    are cut off first."""
    if a == b:
        return 0
    x, y = _codes(a), _codes(b)
    n = min(len(x), len(y))
    diff = np.flatnonzero(x[:n] != y[:n])
    head = int(diff[0]) if len(diff) else n
    x, y = x[head:], y[head:]
    n = min(len(x), len(y))
    diff = np.flatnonzero(x[len(x) - n:][::-1] != y[len(y) - n:][::-1])
    tail = int(diff[0]) if len(diff) else n
    x, y = x[:len(x) - tail], y[:len(y) - tail]
    if len(x) > len(y):
        x, y = y, x
    if not len(x):
        return len(y)
    j = np.arange(len(y) + 1, dtype=np.int64)
    prev, cur = j.copy(), np.empty_like(j)
    for i, c in enumerate(x, 1):
        np.minimum(prev[:-1] + (y != c), prev[1:] + 1, out=cur[1:])
        cur[0] = i
        np.minimum.accumulate(cur - j, out=cur)
        cur += j
        prev, cur = cur, prev
    return int(prev[-1])


def cer(answer, ref):
    """Character error rate of a plain answer against a plain reference, or
    None for an empty reference."""
    return distance(answer, ref) / len(ref) if ref else None


def words_f1(answer, ref):
    """(F1, precision, recall) of the answer's words against the reference's,
    each word counted as often as it occurs, in any order."""
    a, r = Counter(words(answer)), Counter(words(ref))
    na, nr = sum(a.values()), sum(r.values())
    if not na and not nr:
        return 1.0, 1.0, 1.0
    both = sum((a & r).values())
    p, rc = (both / na if na else 0.0), (both / nr if nr else 0.0)
    return (2 * p * rc / (p + rc) if p + rc else 0.0), p, rc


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
