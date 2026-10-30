#!/usr/bin/env python3
"""Xiaomi-OCR-0 writes tables as OTSL; olmOCR-bench's table tests read HTML or
markdown. Rewrite each OTSL run as an HTML table, everything else untouched.

    otsl2html.py IN.md OUT.md

OTSL (Docling's): a row is cells ending in <nl>; <fcel> opens a cell with
text, <ecel> an empty one, <lcel> continues the cell to its left, <ucel> the
one above, <xcel> both. Xiaomi marks no header cells, so the first row is
written as <th> in a <thead>: the reading a markdown table would give it.
"""
import html
import re
import sys

TAG = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|ched|rhed|srow|nl)>")
RUN = re.compile(r"(?:<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed|srow)>.*?)+?<nl>(?:(?:<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed|srow)>.*?)*?<nl>)*",
                 re.S)


def parse(run):
    rows, row = [], []
    pos = 0
    toks = list(TAG.finditer(run))
    for i, m in enumerate(toks):
        end = toks[i + 1].start() if i + 1 < len(toks) else len(run)
        kind, text = m.group(1), run[m.end():end].strip()
        if kind == "nl":
            rows.append(row)
            row = []
        else:
            row.append((kind, text))
    if row:
        rows.append(row)
    return rows


def to_html(rows):
    w = max((len(r) for r in rows), default=0)
    grid = [r + [("ecel", "")] * (w - len(r)) for r in rows]
    out = ["<table>"]
    for i, r in enumerate(grid):
        cells = []
        for j, (kind, text) in enumerate(r):
            if kind in ("lcel", "ucel", "xcel"):
                continue
            cs = 1
            while j + cs < w and grid[i][j + cs][0] == "lcel":
                cs += 1
            rs = 1
            while i + rs < len(grid) and grid[i + rs][j][0] == "ucel":
                rs += 1
            tag = "th" if i == 0 else "td"
            attrs = (' colspan="%d"' % cs if cs > 1 else "") + (' rowspan="%d"' % rs if rs > 1 else "")
            cells.append("<%s%s>%s</%s>" % (tag, attrs, html.escape(text, quote=False), tag))
        row = "<tr>" + "".join(cells) + "</tr>"
        out.append("<thead>" + row + "</thead>" if i == 0 else row)
    out.append("</table>")
    return "\n".join(out)


def convert(text):
    return RUN.sub(lambda m: to_html(parse(m.group(0))), text)


if __name__ == "__main__":
    src = open(sys.argv[1], encoding="utf-8", errors="replace").read()  # a lone byte token is not UTF-8
    open(sys.argv[2], "w", encoding="utf-8").write(convert(src))
