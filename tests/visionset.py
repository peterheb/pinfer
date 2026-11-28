#!/usr/bin/env python3
"""The image set a vision encoder's quantisation is chosen on, built once.

    python3 -I tests/visionset.py ~/pinfer-models/tmp/vision/quant

Two measurements are made on it (tests/visionsample.py): paired nll of the
f32 model's own sampled answers, which estimates KL(f32 || build) per image,
and changed answers on questions with a checkable short answer. The second
expects fine detail to break first, so two thirds of the set is text:

  photo   COCO val2014 photographs with VQA v2 questions and their ten human
          answers each (yes/no, counting, colours and other one-word answers).
  scene   TextVQA val: OpenImages photographs of signs, labels, screens and
          print, with TextVQA's ten human answers.
  ocr     one line of text (two words and a number) on a plain 512 x 512
          canvas, in four fonts at ten sizes from 7 to 28 px: the size at
          which a build starts misreading is the ladder's answer.
  chart   bar, line and pie charts drawn with matplotlib from random data.
  doc     receipts, tables and invoices.
  screen  terminal sessions and settings dialogs.

The last four are rendered here, so their answers are exact by construction
and they carry no licence beyond the fonts' (DejaVu: Bitstream Vera licence,
Liberation: SIL OFL), neither of which restricts what is rendered with them.
Every synthetic canvas is at most 262144 pixels with both sides a multiple
of 32, so any image-token budget of 256 or more sees it unresized, and the
px figure in the manifest is the px the encoder sees.

The real images are only the ones a README can cite and pinfer could
redistribute: COCO is not uniformly free (its images carry their Flickr
licences, most of them NC or ND), so a COCO image is used only when COCO lists
it as CC BY 2.0 or "no known copyright restrictions" AND its Flickr page,
fetched here, still says the same; the page also gives the author for the
attribution, which COCO does not carry. OpenImages lists all of TextVQA's
images as CC BY 2.0 and says to check each one, so the same Flickr check
applies where Flickr will serve the page (an image whose page is gone or
now says otherwise is out; one Flickr refused to serve keeps OpenImages'
per-image listing and says "not checked" in the manifest), and an image
whose OpenImages Rotation is anything but 0 (or unknown) is skipped rather
than guessed at. The annotations - VQA v2's and
TextVQA's - are CC BY 4.0. Only questions the humans agree on are used:
the majority answer from at least 8 of 10 annotators for VQA v2 (6 for
counting, which people do less consistently) and 5 of 10 for TextVQA; an
answer is right when it matches one that 3 or more of them gave, which is
VQA's own accuracy of 1.

Everything downloaded lands under OUT/dl (metadata) and OUT/src (images) and
is treated as data: this script is never run from inside OUT. A second run
reuses what is there, so the set is downloaded once. The canonical inputs are
OUT/img/*.ppm, the pixels themselves with no decoder between (real images are stored at
TextVQA's recorded size, or COCO's own, which is at most 640 px a side), and
OUT/set.jsonl lists each image with its prompts and questions; MANIFEST.tsv
is the same as a table with the licence and attribution of every file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import random
import re
import sys
import time
import urllib.request
import zipfile

URLS = {
    "textvqa": "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json",
    "oi_meta": "https://storage.googleapis.com/openimages/2018_04/train/"
               "train-images-boxable-with-rotation.csv",
    "coco_ann": "http://images.cocodataset.org/annotations/annotations_trainval2014.zip",
    "vqa_ann": "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip",
    "vqa_q": "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip",
}
OI_IMAGE = "https://s3.amazonaws.com/open-images-dataset/train/%s.jpg"
FLICKR_PAGE = "https://www.flickr.com/photo.gne?id=%s"
UA = {"User-Agent": "pinfer-visionset/1 (offline evaluation set; one fetch per file)"}

# Licenses an image may carry to be in the set, as Flickr and the datasets
# spell them. CC BY at any version, CC0, and the public-domain marks.
FREE = {
    "https://creativecommons.org/licenses/by/2.0/": "CC BY 2.0",
    "https://creativecommons.org/licenses/by/4.0/": "CC BY 4.0",
    "https://creativecommons.org/publicdomain/zero/1.0/": "CC0 1.0",
    "https://creativecommons.org/publicdomain/mark/1.0/": "Public Domain Mark 1.0",
    "https://www.flickr.com/commons/usage/": "No known copyright restrictions",
    "http://www.usa.gov/copyright.shtml": "United States Government Work",
}

N_PHOTO, N_SCENE = 66, 54
SEED = 20261014

SUFFIX = "\nAnswer the question using a single word or phrase."
SAMPLE_PROMPT = {
    "photo": "Describe this image.",
    "scene": "Describe this image, including any text you can read in it.",
    "ocr": "What does the text in this image say?",
    "chart": "Describe this chart, including its title, labels and values.",
    "doc": "Transcribe the text in this image.",
    "screen": "Describe this screenshot, including the text in it.",
}


def lic_url(u):
    u = u.strip().replace("http://creativecommons.org", "https://creativecommons.org")
    u = u.replace("http://www.flickr.com", "https://www.flickr.com").replace(
        "http://flickr.com", "https://www.flickr.com")
    return u if u.endswith("/") or u.endswith(".shtml") else u + "/"


def fetch(url, path, retries=3):
    """url -> path, once. Returns the path; a file already there is kept."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                data = r.read()
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return path
        except Exception as e:                          # noqa: BLE001 - retried, then reported
            err = e
            time.sleep(2 * (k + 1))
    raise RuntimeError("%s: %s" % (url, err))


FLICKR_BLOCKED = []


def flickr_check(out, photo_id):
    """The photo's licence and author as its Flickr page states them today,
    from the page's schema.org ImageObject; cached as JSON so the page is
    fetched once. None when the page is gone (Flickr redirects a deleted
    photo to Explore) or says nothing.

    Flickr answers 429, then 403, after a few hundred pages in quick
    succession and kept doing so for over an hour from this host (2026-10-14).
    So pages are paced, and once Flickr refuses, the rest of the run gets
    {"unreachable": ...}, which is not cached: a later run checks them."""
    import urllib.error
    cache = os.path.join(out, "dl", "flickr", "%s.json" % photo_id)
    if os.path.exists(cache):
        return json.load(open(cache))
    if FLICKR_BLOCKED:
        return {"unreachable": FLICKR_BLOCKED[0]}
    info = None
    for k in range(3):
        try:
            req = urllib.request.Request(FLICKR_PAGE % photo_id, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                page = r.read().decode("utf-8", "replace")
                final = r.geturl()
            break
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                page, info = "", {"error": "HTTP %d" % e.code}
                break
            err = e
        except Exception as e:                          # noqa: BLE001 - network: wait and retry
            err = e
        print("  flickr %s: %s, waiting %d s" % (photo_id, err, 60 * (k + 1)), file=sys.stderr)
        time.sleep(60 * (k + 1))
    else:
        FLICKR_BLOCKED.append(str(err))
        print("  flickr refuses (%s): the remaining pages are left unchecked" % err, file=sys.stderr)
        return {"unreachable": str(err)}
    for block in re.findall(r'<script type="application/ld\+json">(.*?)</script>', page, re.S):
        try:
            doc = json.loads(block)
        except ValueError:
            continue
        for node in doc.get("@graph", []) if isinstance(doc, dict) else []:
            if isinstance(node, dict) and node.get("@type") == "ImageObject":
                a = node.get("author") or node.get("creator") or {}
                info = {"license": lic_url(node.get("license", "")),
                        "author": html.unescape(a.get("name", "")),
                        "author_url": a.get("url", ""),
                        "page": node.get("acquireLicensePage") or final}
    time.sleep(2.0)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(info, open(cache, "w"))
    return info


def flickr_id(url):
    m = re.search(r"/(\d+)_[0-9a-f]+(?:_[a-z])?\.(?:jpg|png|gif)", url)
    return m.group(1) if m else None


# ------------------------------------------------------------- answers ----

NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def norm(s):
    """The comparison form of a short answer: lower case, number words as
    digits, thousands separators and a leading currency sign dropped, a
    decimal comma as a point ("8,90 \u20ac" is 8.90), other punctuation as
    space, articles dropped. VQA's normalisation, compacted."""
    s = s.lower().strip()
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"(?<=\d),(?=\d{1,2}\b)", ".", s)
    s = re.sub(r"[$€£]\s*(?=\d)", "", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    s = re.sub(r"[^\w\s.%]", " ", s)
    words = [NUMBER_WORDS.get(w, w) for w in s.split() if w not in ("a", "an", "the")]
    return " ".join(words)


def accepted(answers, min_votes=3):
    """The answers at least min_votes of the annotators gave, normalised:
    matching any of them is VQA accuracy 1."""
    c = {}
    for a in answers:
        n = norm(a)
        c[n] = c.get(n, 0) + 1
    return sorted(a for a, k in c.items() if k >= min_votes), max(c.values()), c


# ---------------------------------------------------------- real images ----

def to_ppm(src, dst, size=None):
    """Decode src (untrusted) and write it as a binary PPM, resized with
    Pillow's bicubic to `size` when given. Returns (w, h), or None if the file
    is not an RGB-able image or carries an EXIF rotation."""
    from PIL import Image
    try:
        im = Image.open(src)
        im.load()
    except Exception:                                   # noqa: BLE001 - a broken download is skipped
        return None
    if im.getexif().get(0x0112, 1) not in (0, 1):
        return None
    im = im.convert("RGB")
    if size and im.size != tuple(size):
        im = im.resize(tuple(size), Image.BICUBIC)
    with open(dst, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % im.size)
        f.write(im.tobytes())
    return im.size


def build_photo(out, rng):
    z = zipfile.ZipFile(fetch(URLS["coco_ann"], os.path.join(out, "dl", "annotations_trainval2014.zip")))
    cap = json.loads(z.read("annotations/captions_val2014.json"))
    coco_lic = {l["id"]: lic_url(l["url"]) for l in cap["licenses"]}
    images = {i["id"]: i for i in cap["images"] if coco_lic[i["license"]] in FREE}
    qs = json.loads(zipfile.ZipFile(fetch(URLS["vqa_q"], os.path.join(out, "dl", "v2_Questions_Val_mscoco.zip")))
                    .read("v2_OpenEnded_mscoco_val2014_questions.json"))["questions"]
    ann = json.loads(zipfile.ZipFile(fetch(URLS["vqa_ann"], os.path.join(out, "dl", "v2_Annotations_Val_mscoco.zip")))
                     .read("v2_mscoco_val2014_annotations.json"))["annotations"]
    qtext = {q["question_id"]: q["question"] for q in qs}
    per_img = {}
    for a in ann:
        if a["image_id"] not in images:
            continue
        acc, top, _ = accepted([x["answer"] for x in a["answers"]])
        kind = a["answer_type"]                        # yes/no, number, other
        need = 6 if kind == "number" else 8
        if top < need or not acc:
            continue
        per_img.setdefault(a["image_id"], []).append(dict(
            qid="vqa%d" % a["question_id"], question=qtext[a["question_id"]],
            answers=acc, match="number" if kind == "number" else "exact",
            type=kind, origin="VQA v2 val, human answers (>=3 of 10 annotators)"))
    ids = sorted(per_img)
    rng.shuffle(ids)
    items, tried = [], 0
    for iid in ids:
        if len(items) >= N_PHOTO:
            break
        im = images[iid]
        pid = flickr_id(im["flickr_url"])
        listed = coco_lic[im["license"]]
        fl = flickr_check(out, pid) if pid else None
        tried += 1
        if not fl or fl.get("license") != listed:
            continue
        name = "photo-coco%012d" % iid
        src = fetch(im["coco_url"], os.path.join(out, "src", "coco", im["file_name"]))
        size = to_ppm(src, os.path.join(out, "img", name + ".ppm"))
        if not size:
            continue
        q = per_img[iid]
        # one counting question when there is one, then the others in order of
        # type, two at most: counting is what a lost detail shows up in first.
        q.sort(key=lambda x: ({"number": 0, "other": 1, "yes/no": 2}[x["type"]], x["qid"]))
        items.append(dict(
            file=name + ".ppm", category="photo", width=size[0], height=size[1],
            source="COCO val2014 %s" % im["file_name"], source_url=fl["page"],
            download_url=im["coco_url"], license=FREE[listed], license_url=listed,
            attribution="%s on Flickr (%s), via COCO" % (fl["author"], fl["author_url"]),
            license_check="COCO lists %s; Flickr page says %s (%s)" % (
                FREE[listed], FREE[fl["license"]], time.strftime("%Y-%m-%d")),
            questions=q[:2]))
    print("photo: %d images from %d Flickr checks" % (len(items), tried), file=sys.stderr)
    return items


def build_scene(out, rng):
    tv = json.load(open(fetch(URLS["textvqa"], os.path.join(out, "dl", "TextVQA_0.5.1_val.json"))))["data"]
    per_img = {}
    for d in tv:
        acc, top, _ = accepted(d["answers"])
        if top < 5 or not acc or "unanswerable" in acc:
            continue
        numeric = all(re.fullmatch(r"\d+(\.\d+)?", a) for a in acc)
        per_img.setdefault(d["image_id"], {"meta": d, "q": []})["q"].append(dict(
            qid="tvqa%d" % d["question_id"], question=d["question"], answers=acc,
            match="number" if numeric else "exact", type="number" if numeric else "text",
            origin="TextVQA 0.5.1 val, human answers (>=3 of 10 annotators)"))
    want = set(per_img)
    meta = {}
    with open(fetch(URLS["oi_meta"], os.path.join(out, "dl", "train-images-boxable-with-rotation.csv")),
              newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["ImageID"] in want:
                meta[r["ImageID"]] = r
    ids = sorted(i for i in want if i in meta and meta[i]["Rotation"] in ("0.0", "0"))
    rng.shuffle(ids)
    items, tried = [], 0
    for iid in ids:
        if len(items) >= N_SCENE:
            break
        m = meta[iid]
        listed = lic_url(m["License"])
        if listed not in FREE:
            continue
        pid = m["OriginalLandingURL"].rstrip("/").rsplit("/", 1)[-1]
        fl = flickr_check(out, pid)
        tried += 1
        # a page that is gone or now says something else is out; a page Flickr
        # would not serve leaves OpenImages' listing, recorded as unchecked
        if not fl or fl.get("error") or ("license" in fl and fl["license"] != listed):
            continue
        if "license" in fl:
            check = "OpenImages lists %s; Flickr page says %s (%s)" % (
                FREE[listed], FREE[fl["license"]], time.strftime("%Y-%m-%d"))
        else:
            check = "OpenImages lists %s; Flickr page not checked (%s, %s)" % (
                FREE[listed], fl["unreachable"], time.strftime("%Y-%m-%d"))
        d = per_img[iid]["meta"]
        name = "scene-oi%s" % iid
        url = OI_IMAGE % iid
        src = fetch(url, os.path.join(out, "src", "openimages", iid + ".jpg"))
        size = to_ppm(src, os.path.join(out, "img", name + ".ppm"), (d["image_width"], d["image_height"]))
        if not size:
            continue
        items.append(dict(
            file=name + ".ppm", category="scene", width=size[0], height=size[1],
            source="OpenImages train %s (TextVQA val)" % iid, source_url=m["OriginalLandingURL"],
            download_url=url, license=FREE[listed], license_url=listed,
            attribution="%s on Flickr (%s), via OpenImages" % (m["Author"], m["AuthorProfileURL"]),
            license_check=check,
            questions=sorted(per_img[iid]["q"], key=lambda x: x["qid"])[:2]))
    print("scene: %d images from %d candidates, %d of them checked on Flickr" % (
        len(items), tried, sum("says" in i["license_check"] for i in items)), file=sys.stderr)
    return items


# ------------------------------------------------------------ synthetic ----

FONTS = {
    "DejaVu Sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVu Serif": "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "DejaVu Sans Mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "Liberation Serif": "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "Liberation Sans": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
}
OCR_SIZES = (7, 8, 9, 10, 11, 12, 14, 16, 20, 28)
WORDS = ("amber anchor apple arrow basket beacon birch bottle bridge candle canyon carpet "
         "castle cedar copper cotton crystal desert dragon falcon feather forest garden "
         "glacier granite harbor helmet island jacket kettle lantern lemon marble meadow "
         "mirror monkey needle orchard otter pencil pepper pillow planet pocket rabbit "
         "ribbon river saddle silver socket spider spring stone summer tiger timber tunnel "
         "valley velvet violet walnut window winter yellow").split()
SYNTH_LICENSE = "none (rendered by tests/visionset.py)"


def font(name, px):
    from PIL import ImageFont
    return ImageFont.truetype(FONTS[name], px)


def save_rgb(im, out, name):
    with open(os.path.join(out, "img", name + ".ppm"), "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % im.size)
        f.write(im.convert("RGB").tobytes())


def synth_item(name, cat, im, questions, note):
    return dict(file=name + ".ppm", category=cat, width=im.size[0], height=im.size[1],
                source="synthetic: " + note, source_url="", download_url="",
                license=SYNTH_LICENSE, license_url="", attribution="", license_check="",
                questions=questions)


def q(qid, question, answers, match, typ, origin="synthetic ground truth"):
    return dict(qid=qid, question=question, answers=list(answers), match=match, type=typ,
                origin=origin)


def build_ocr(out, rng):
    from PIL import Image, ImageDraw
    items = []
    for fname in ("DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono", "Liberation Serif"):
        for px in OCR_SIZES:
            text = "%s %s %d" % (rng.choice(WORDS), rng.choice(WORDS), rng.randrange(1000, 10000))
            im = Image.new("RGB", (512, 512), "white")
            dr = ImageDraw.Draw(im)
            f = font(fname, px)
            l, t, r, b = dr.textbbox((0, 0), text, font=f)
            cap = dr.textbbox((0, 0), "H", font=f)
            dr.text(((512 - (r - l)) // 2 - l, (512 - (b - t)) // 2 - t), text, font=f, fill="black")
            name = "ocr-%s-%02dpx" % (fname.lower().replace(" ", ""), px)
            save_rgb(im, out, name)
            it = synth_item(name, "ocr", im, [q(name, "What does the text in this image say?",
                                                  [text], "text", "ocr")],
                            "%s at %d px (cap height %d px), black on white" % (fname, px, cap[3] - cap[1]))
            it.update(font=fname, px=px, cap_px=cap[3] - cap[1], text=text)
            items.append(it)
    return items


CATS = ("Apples Bananas Cherries Grapes Lemons Mangoes Oranges Pears Plums Kiwis".split(),
        "Oslo Lima Cairo Perth Quito Hanoi Dakar Porto Kyoto Tunis".split(),
        "Bikes Buses Cars Trains Ferries Trams Taxis Scooters".split())
TITLES = ("Fruit sold in %d", "Visitors by city, %d", "Trips by mode, %d")


def build_chart(out, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    items = []
    for k in range(24):
        kind = ("bar", "line", "pie")[k % 3]
        fig = plt.figure(figsize=(5.12, 3.84), dpi=100)
        ax = fig.add_subplot(111)
        name = "chart-%s-%02d" % (kind, k)
        qs = []
        if kind == "bar":
            pool = CATS[k % 3]
            n = rng.randrange(4, 8)
            cats = rng.sample(pool, n)
            vals = rng.sample(range(10, 96), n)
            # the winner clear of the runner-up by 5, so it is a reading and not a squint
            if sorted(vals)[-1] - sorted(vals)[-2] < 5:
                vals[vals.index(max(vals))] += 5
            top = cats[vals.index(max(vals))]
            title = TITLES[k % 3] % rng.randrange(2015, 2025)
            bars = ax.bar(cats, vals, color="#4C72B0")
            labelled = (k // 3) % 2 == 0
            if labelled:
                ax.bar_label(bars, labels=[str(v) for v in vals], padding=2)
            ax.set_title(title)
            ax.set_ylim(0, 110)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            qs.append(q(name + "-top", "Which category has the highest value?", [top], "exact", "label"))
            qs.append(q(name + "-n", "How many bars are in this chart?", [str(n)], "number", "count"))
            if labelled:
                c = rng.randrange(n)
                qs.append(q(name + "-val", "What is the value for %s?" % cats[c], [str(vals[c])],
                            "number", "value"))
            else:
                qs.append(q(name + "-title", "What is the title of this chart?", [title], "exact", "text"))
        elif kind == "line":
            y0 = rng.randrange(2000, 2015)
            years = list(range(y0, y0 + 8))
            base = rng.randrange(20, 400)
            vals = [base]
            for _ in years[1:]:
                vals.append(max(1, vals[-1] + rng.randrange(-base // 4 - 5, base // 4 + 6)))
            peak = years[vals.index(max(vals))]
            while vals.count(max(vals)) > 1:
                vals[vals.index(max(vals))] -= 1
                peak = years[vals.index(max(vals))]
            ylab = rng.choice(("Rainfall (mm)", "Members", "Sales (units)", "Visitors (k)"))
            ax.plot(years, vals, marker="o", color="#DD8452")
            ax.set_xticks(years)
            ax.set_ylabel(ylab)
            ax.set_title("%s, %d-%d" % (ylab.split(" (")[0], years[0], years[-1]))
            ax.grid(True, alpha=0.3)
            fig.canvas.draw()
            lo, hi = ax.get_ylim()
            ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
            ytop = ticks[-1]
            ytop_s = str(int(ytop)) if float(ytop).is_integer() else str(ytop)
            qs.append(q(name + "-peak", "In which year is the value highest?", [str(peak)], "number", "label"))
            qs.append(q(name + "-ymax", "What is the largest number on the y-axis?", [ytop_s],
                        "number", "axis"))
            qs.append(q(name + "-ylab", "What is the label of the y-axis?", [ylab, ylab.split(" (")[0]],
                        "exact", "text"))
        else:
            pool = CATS[k % 3]
            n = rng.randrange(3, 6)
            cats = rng.sample(pool, n)
            cuts = sorted(rng.sample(range(5, 96), n - 1))
            pct = [b - a for a, b in zip([0] + cuts, cuts + [100])]
            while min(pct) < 5:
                cuts = sorted(rng.sample(range(5, 96), n - 1))
                pct = [b - a for a, b in zip([0] + cuts, cuts + [100])]
            ax.pie(pct, labels=cats, autopct=lambda p: "%d%%" % round(p), startangle=90,
                   counterclock=False, textprops={"fontsize": 10})
            ax.set_title(TITLES[k % 3] % rng.randrange(2015, 2025))
            c = rng.randrange(n)
            qs.append(q(name + "-pct", "What percentage is %s?" % cats[c], [str(pct[c])], "number", "value"))
            qs.append(q(name + "-n", "How many slices does this pie chart have?", [str(n)], "number", "count"))
            big = cats[pct.index(max(pct))]
            if pct.count(max(pct)) == 1:
                qs.append(q(name + "-top", "Which slice is the largest?", [big], "exact", "label"))
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        from PIL import Image
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        assert im.size == (512, 384), im.size
        save_rgb(im, out, name)
        items.append(synth_item(name, "chart", im, qs, "matplotlib %s chart, DejaVu Sans 10 pt at 100 dpi" % kind))
    return items


STORES = ("Harbor Grocer", "Cedar Market", "Blue Kettle Cafe", "Northside Hardware",
          "Lantern Books", "Maple Pharmacy", "Copper Deli")
GOODS = ("Milk 1L", "Bread", "Eggs x12", "Coffee 250g", "Apples 1kg", "Rice 2kg", "Butter",
         "Tea 50 bags", "Pasta 500g", "Soap", "Batteries AA", "Notebook", "Tomatoes", "Cheese 200g")


def draw_lines(dr, x, y, lines, f, gap, fill="black"):
    for s in lines:
        dr.text((x, y), s, font=f, fill=fill)
        y += gap
    return y


def build_doc(out, rng):
    from PIL import Image, ImageDraw
    items = []
    for k in range(20):
        kind = ("receipt", "table", "invoice")[k % 3]
        name = "doc-%s-%02d" % (kind, k)
        px = (11, 12, 13, 14, 16)[k % 5]
        qs = []
        if kind == "receipt":
            im = Image.new("RGB", (448, 576), "white")
            dr = ImageDraw.Draw(im)
            fm = font("DejaVu Sans Mono", px)
            store = rng.choice(STORES)
            items_ = rng.sample(GOODS, rng.randrange(4, 7))
            prices = [rng.randrange(99, 1999) for _ in items_]
            sub = sum(prices)
            tax = round(sub * 0.08)
            total = sub + tax
            w = 34
            lines = [store.upper().center(w), ("%d %s St" % (rng.randrange(10, 999), rng.choice(WORDS).title())).center(w),
                     "-" * w]
            lines += ["%-24s%10s" % (g, "%.2f" % (p / 100)) for g, p in zip(items_, prices)]
            lines += ["-" * w, "%-24s%10s" % ("SUBTOTAL", "%.2f" % (sub / 100)),
                      "%-24s%10s" % ("TAX 8%", "%.2f" % (tax / 100)),
                      "%-24s%10s" % ("TOTAL", "%.2f" % (total / 100)), "",
                      "THANK YOU".center(w)]
            draw_lines(dr, 24, 30, lines, fm, int(px * 1.5))
            c = rng.randrange(len(items_))
            qs.append(q(name + "-total", "What is the total on this receipt?", ["%.2f" % (total / 100)],
                        "number", "value"))
            qs.append(q(name + "-store", "What is the name of the store?", [store], "exact", "text"))
            qs.append(q(name + "-item", "How much does the %s cost?" % items_[c],
                        ["%.2f" % (prices[c] / 100)], "number", "value"))
        elif kind == "table":
            im = Image.new("RGB", (512, 512), "white")
            dr = ImageDraw.Draw(im)
            fs, fb = font("DejaVu Sans", px), font("DejaVu Sans", px + 3)
            cities = rng.sample(CATS[1], 6)
            cols = ("City", "Population", "Area (km2)", "Founded")
            rows = [(c, "%d" % rng.randrange(20000, 990000), "%d" % rng.randrange(40, 900),
                     "%d" % rng.randrange(900, 1900)) for c in cities]
            title = "Table %d. Selected cities" % rng.randrange(1, 9)
            dr.text((24, 24), title, font=fb, fill="black")
            xs = (24, 140, 270, 400)
            y = 24 + int(px * 3)
            rh = int(px * 2.2)
            for x, h in zip(xs, cols):
                dr.text((x, y), h, font=fs, fill="black")
            dr.line((20, y + rh - 4, 492, y + rh - 4), fill="black")
            for r in rows:
                y += rh
                for x, v in zip(xs, r):
                    dr.text((x, y), v, font=fs, fill="black")
            r = rng.randrange(6)
            c = rng.randrange(1, 4)
            qs.append(q(name + "-cell", "What is the %s of %s in the table?" % (
                cols[c].split(" (")[0].lower(), rows[r][0]), [rows[r][c]], "number", "value"))
            big = max(rows, key=lambda x: int(x[1]))[0]
            qs.append(q(name + "-max", "Which city in the table has the largest population?", [big],
                        "exact", "label"))
        else:
            im = Image.new("RGB", (512, 512), "white")
            dr = ImageDraw.Draw(im)
            fs, fb = font("DejaVu Serif", px), font("DejaVu Serif", px + 8)
            inv = rng.randrange(10000, 99999)
            amount = rng.randrange(10000, 999999)
            amt = "{:,.2f}".format(amount / 100)
            who = rng.choice(STORES)
            dr.text((32, 32), "INVOICE", font=fb, fill="black")
            lines = ["Invoice No. %d" % inv, "Date: %d %s 2024" % (rng.randrange(1, 29), rng.choice(
                ("March", "April", "May", "June", "July"))), "", "Bill to:", who,
                "%d %s Road" % (rng.randrange(1, 300), rng.choice(WORDS).title()), "",
                "Description: consulting services", "Hours: %d" % rng.randrange(3, 60), "",
                "Amount due: $%s" % amt, "Payment within 30 days."]
            draw_lines(dr, 32, 32 + px + 30, lines, fs, int(px * 1.7))
            qs.append(q(name + "-no", "What is the invoice number?", [str(inv)], "number", "value"))
            qs.append(q(name + "-amt", "What is the amount due?", ["%.2f" % (amount / 100)], "number", "value"))
            qs.append(q(name + "-to", "Who is the invoice billed to?", [who], "exact", "text"))
        save_rgb(im, out, name)
        items.append(synth_item(name, "doc", im, qs, "%s at %d px" % (kind, px)))
    return items


ERRS = ("undefined reference to `%s'", "'%s' undeclared (first use in this function)",
        "implicit declaration of function '%s'", "expected ';' before '%s'")


def build_screen(out, rng):
    from PIL import Image, ImageDraw
    items = []
    for k in range(16):
        kind = ("terminal", "dialog")[k % 2]
        name = "screen-%s-%02d" % (kind, k)
        px = (11, 12, 13, 14)[k % 4]
        qs = []
        if kind == "terminal":
            im = Image.new("RGB", (576, 448), (30, 30, 30))
            dr = ImageDraw.Draw(im)
            dr.rectangle((0, 0, 576, 24), fill=(60, 60, 60))
            dr.text((10, 5), "user@pi: ~/src", font=font("DejaVu Sans", 12), fill=(220, 220, 220))
            f = font("DejaVu Sans Mono", px)
            fn = "%s_%s.c" % (rng.choice(WORDS), rng.choice(WORDS))
            line = rng.randrange(12, 980)
            sym = "%s_%s" % (rng.choice(WORDS), rng.choice(("init", "read", "free", "open", "step")))
            err = rng.choice(ERRS) % sym
            nwarn = rng.randrange(2, 9)
            lines = ["$ make", "cc -O2 -Wall -c main.c -o main.o", "cc -O2 -Wall -c %s -o %s" % (fn, fn[:-2] + ".o"),
                     "%s:%d:%d: error: %s" % (fn, line, rng.randrange(2, 40), err),
                     "make: *** [Makefile:%d: %s] Error 1" % (rng.randrange(5, 60), fn[:-2] + ".o"),
                     "$ grep -c warning build.log", str(nwarn), "$ "]
            draw_lines(dr, 10, 36, lines, f, int(px * 1.6), fill=(210, 210, 210))
            qs.append(q(name + "-line", "On which line number is the error?", [str(line)], "number", "value"))
            qs.append(q(name + "-file", "Which file has the error?", [fn], "text", "text"))
            qs.append(q(name + "-warn", "What number did the grep command print?", [str(nwarn)], "number", "value"))
        else:
            im = Image.new("RGB", (576, 448), (236, 236, 236))
            dr = ImageDraw.Draw(im)
            fs, fb = font("DejaVu Sans", px), font("DejaVu Sans", px + 2)
            title = rng.choice(("Network settings", "Server settings", "Device settings", "Account"))
            dr.rectangle((40, 40, 536, 408), fill="white", outline=(150, 150, 150))
            dr.rectangle((40, 40, 536, 72), fill=(70, 110, 170))
            dr.text((52, 48), title, font=fb, fill="white")
            user = "%s%d" % (rng.choice(WORDS), rng.randrange(1, 99))
            port = rng.randrange(1024, 65000)
            batt = rng.randrange(3, 99)
            host = "%s.local" % rng.choice(WORDS)
            fields = [("Username", user), ("Host", host), ("Port", str(port)), ("Battery", "%d%%" % batt),
                      ("Timeout (s)", str(rng.randrange(5, 120)))]
            y = 92
            for lab, v in fields:
                dr.text((60, y), lab + ":", font=fs, fill=(40, 40, 40))
                dr.rectangle((210, y - 4, 500, y + px + 6), outline=(170, 170, 170))
                dr.text((218, y), v, font=fs, fill="black")
                y += int(px * 3)
            btn = rng.choice(("Apply", "Save", "Connect"))
            dr.rectangle((330, 350, 420, 385), fill=(70, 110, 170))
            dr.text((345, 360), btn, font=fs, fill="white")
            dr.rectangle((432, 350, 522, 385), outline=(120, 120, 120))
            dr.text((447, 360), "Cancel", font=fs, fill="black")
            qs.append(q(name + "-port", "What is the port number?", [str(port)], "number", "value"))
            qs.append(q(name + "-user", "What is the username?", [user], "text", "text"))
            qs.append(q(name + "-batt", "What battery percentage is shown?", [str(batt)], "number", "value"))
            qs.append(q(name + "-btn", "What does the blue button say?", [btn], "exact", "text"))
        save_rgb(im, out, name)
        items.append(synth_item(name, "screen", im, qs, "%s at %d px" % (kind, px)))
    return items


# ------------------------------------------------------------- manifest ----

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tsv(s):
    return str(s).replace("\t", " ").replace("\n", " ")


def write_manifest(out, items):
    with open(os.path.join(out, "set.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    cols = ("file", "category", "width", "height", "sha256", "source", "source_url", "download_url",
            "license", "license_url", "attribution", "license_check", "sample_prompt",
            "questions", "answers", "answer_origin")
    with open(os.path.join(out, "MANIFEST.tsv"), "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for it in items:
            row = dict(it, sample_prompt=it["prompts"][0],
                       questions=" || ".join(x["question"] for x in it["questions"]),
                       answers=" || ".join(" | ".join(x["answers"]) for x in it["questions"]),
                       answer_origin=" || ".join(sorted(set(x["origin"] for x in it["questions"]))))
            f.write("\t".join(tsv(row.get(c, "")) for c in cols) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", help="the set's directory (outside the repo)")
    ap.add_argument("--rebuild", action="store_true", help="replace an existing set.jsonl")
    a = ap.parse_args(argv)
    out = os.path.abspath(os.path.expanduser(a.out))
    if os.path.abspath(os.getcwd()).startswith(out):
        sys.exit("run this from outside %s: what is downloaded there is data, not code" % out)
    if os.path.exists(os.path.join(out, "set.jsonl")) and not a.rebuild:
        sys.exit("%s/set.jsonl exists: the set is fixed once its reference answers are drawn "
                 "(a rebuild re-runs the Flickr checks, which can pick other images); "
                 "--rebuild to make a new one" % out)
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    items = []
    # each part its own generator, so adding images to one leaves the others as they were
    for build, seed in ((build_photo, 1), (build_scene, 2), (build_ocr, 3), (build_chart, 4),
                        (build_doc, 5), (build_screen, 6)):
        items += build(out, random.Random(SEED + seed))
    for it in items:
        it["sha256"] = sha256(os.path.join(out, "img", it["file"]))
        it["prompts"] = [SAMPLE_PROMPT[it["category"]]]
    write_manifest(out, items)
    by = {}
    for it in items:
        c = by.setdefault(it["category"], [0, 0])
        c[0] += 1
        c[1] += len(it["questions"])
    for c, (n, nq) in by.items():
        print("%-7s %4d images %4d questions" % (c, n, nq))
    print("total   %4d images %4d questions" % (len(items), sum(len(i["questions"]) for i in items)))


if __name__ == "__main__":
    main()
