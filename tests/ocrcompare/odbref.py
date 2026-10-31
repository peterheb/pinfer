#!/usr/bin/env python3
"""OmniDocBench's ground truth as ocr-compare references, so that `pinfer-tools
ocr-compare` can be checked against a published benchmark's truth.

    odbref.py OmniDocBench.json PAGES

For every png or jpg in PAGES whose name, less its extension, is a page of
OmniDocBench.json (page_info.image_path, less its extension), this writes
PAGES/NAME.ref.md: the page's text in the benchmark's reading order, a block
a paragraph, a formula as its LaTeX and a table as its HTML. Then

    pinfer-tools ocr-compare PAGES models/

scores every OCR file against it.

The blocks are the ones OmniDocBench's end-to-end evaluation reads as page
text (src/dataset/end2end_dataset.py, process_get_matched_elements, at
ea2d138): body text, titles, code, references, captions, footnotes and
display formulas, plus its tables. Its running headers, footers and page
numbers are written too, each line between <furniture> and </furniture>:
the benchmark matches them and then leaves them out of its text score, and
ocr-compare, given them marked, counts them neither for a file nor against
it, so Xiaomi-OCR-0 is not charged for leaving out what its prompt asks it
to, nor the other two for writing it. The benchmark gives most of them no
reading order (71 of the 101 on the bake-off's 40 pages), and some an order
in the middle of the body, so they go where a file writes them: those in the
top half of the page before the body, the rest after it, top to bottom.
Figures, masks and the blocks it abandons hold no text it scores.

As the benchmark does, blocks joined by a "truncated" relation (a paragraph
split across columns) become one, at the first one's place; their parts are
joined with a space, where the benchmark joins them with nothing, which glues
an English word to the next (ocr-compare drops a space beside a CJK character,
so Chinese reads the same either way). The benchmark sorts a block with no
order first; here it goes last, top to bottom, since the blocks it has none
for are footnotes at the bottom of the page.
"""
import argparse
import json
import os
import sys

TEXT = ["text_block", "title", "code_txt", "code_txt_caption", "reference", "equation_caption",
        "figure_caption", "figure_footnote", "table_caption", "table_footnote", "code_algorithm",
        "code_algorithm_caption", "page_footnote"]
FURNITURE = ["header", "footer", "page_number"]


def block_text(b):
    if b["category_type"] == "equation_isolated":
        return b.get("latex") or ""
    if b["category_type"] == "table":
        return b.get("html") or b.get("latex") or ""
    return b.get("text") or ""


def merged(page):
    """The page's blocks with each truncated group made one block, as
    end2end_dataset.get_page_elements does."""
    groups = []
    for r in page.get("extra", {}).get("relation", []):
        if r.get("relation_type") != "truncated":
            continue
        g = {r["source_anno_id"], r["target_anno_id"]}
        rest = [h for h in groups if not h & g]
        for h in groups:
            if h & g:
                g |= h
        groups = rest + [g]
    of = {a: i for i, g in enumerate(groups) for a in g}
    out, parts = [], {}
    for b in page["layout_dets"]:
        if b.get("ignore"):
            continue
        if b["anno_id"] in of:
            parts.setdefault(of[b["anno_id"]], []).append(b)
        else:
            out.append(dict(b, text=block_text(b)))
    for bs in parts.values():
        bs.sort(key=lambda b: b["order"] if b.get("order") is not None else 1e9)
        out.append(dict(bs[0], text=" ".join(block_text(b) for b in bs)))
    return out


def reference(page):
    """The page's text, a block a paragraph, in reading order, between its
    furniture at the top and its furniture at the bottom."""
    blocks = [b for b in merged(page) if b["text"].strip()]
    top = lambda b: min(b["poly"][1::2]) if b.get("poly") else 0
    left = lambda b: min(b["poly"][0::2]) if b.get("poly") else 0
    body = [b for b in blocks if b["category_type"] in TEXT + ["equation_isolated", "table"]]
    body.sort(key=lambda b: (b.get("order") is None, b.get("order") or 0, top(b)))
    fur = sorted((b for b in blocks if b["category_type"] in FURNITURE), key=lambda b: (top(b), left(b)))
    height = page.get("page_info", {}).get("height") or max(
        [max(b["poly"][1::2]) for b in page["layout_dets"] if b.get("poly")] or [0])
    mark = lambda b: "\n".join("<furniture>%s</furniture>" % ln.strip()
                               for ln in b["text"].splitlines() if ln.strip())
    parts = ([mark(b) for b in fur if top(b) < height / 2] + [b["text"].strip() for b in body]
             + [mark(b) for b in fur if top(b) >= height / 2])
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gt", help="OmniDocBench.json")
    ap.add_argument("pages", help="the directory of page images")
    a = ap.parse_args(argv)
    gt = {os.path.splitext(p["page_info"]["image_path"])[0]: p for p in json.load(open(a.gt))}
    wrote = missing = 0
    for name in sorted(os.listdir(a.pages)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        if stem not in gt:
            missing += 1
            continue
        with open(os.path.join(a.pages, stem + ".ref.md"), "w", encoding="utf-8") as f:
            f.write("<!-- OmniDocBench ground truth: its running headers, footers and page "
                    "numbers marked as furniture -->\n\n")
            f.write(reference(gt[stem]))
        wrote += 1
    print("wrote %d references%s" % (wrote, ", %d pages are not in %s" % (missing, a.gt)
                                     if missing else ""))
    return 0 if wrote else 1


if __name__ == "__main__":
    sys.exit(main())
