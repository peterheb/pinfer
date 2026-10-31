#!/usr/bin/env python3
"""OmniDocBench's ground truth as ocrbench references, so that `pinfer-tools
ocrbench` can be checked against a published benchmark's truth.

    odbref.py OmniDocBench.json PAGES [--furniture]

For every png or jpg in PAGES whose name, less its extension, is a page of
OmniDocBench.json (page_info.image_path, less its extension), this writes
PAGES/NAME.ref.md: the page's text in the benchmark's reading order, a block
a paragraph, a formula as its LaTeX and a table as its HTML. Then

    pinfer-tools ocrbench PAGES models/

scores every OCR file against it.

The blocks are the ones OmniDocBench's end-to-end evaluation reads as page
text (src/dataset/end2end_dataset.py, process_get_matched_elements, at
ea2d138): body text, titles, code, references, captions, footnotes and
display formulas, plus its tables. The running header, the footer and the
page number are left out unless --furniture: the benchmark matches them and
then drops them from its text score, which a whole-page CER cannot do, and
leaving them in would charge Xiaomi-OCR-0 for what its prompt asks it to leave
out. Figures, masks and the blocks it abandons hold no text it scores.

As the benchmark does, blocks joined by a "truncated" relation (a paragraph
split across columns) become one, at the first one's place; their parts are
joined with a space, where the benchmark joins them with nothing, which glues
an English word to the next (ocrbench drops a space beside a CJK character,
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


def reference(page, furniture=False):
    """The page's text, a block a paragraph, in reading order."""
    keep = set(TEXT + ["equation_isolated", "table"] + (FURNITURE if furniture else []))
    bs = [b for b in merged(page) if b["category_type"] in keep and b["text"].strip()]
    top = lambda b: min(b["poly"][1::2]) if b.get("poly") else 0
    bs.sort(key=lambda b: (b.get("order") is None, b.get("order") or 0, top(b)))
    return "\n\n".join(b["text"].strip() for b in bs) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gt", help="OmniDocBench.json")
    ap.add_argument("pages", help="the directory of page images")
    ap.add_argument("--furniture", action="store_true",
                    help="keep the running header, the footer and the page number")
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
            f.write("<!-- OmniDocBench ground truth, %s -->\n\n" % (
                "with the header, footer and page number" if a.furniture else
                "the page's body; header, footer and page number left out"))
            f.write(reference(gt[stem], a.furniture))
        wrote += 1
    print("wrote %d references%s" % (wrote, ", %d pages are not in %s" % (missing, a.gt)
                                     if missing else ""))
    return 0 if wrote else 1


if __name__ == "__main__":
    sys.exit(main())
