#!/usr/bin/env python3
"""EmbeddingGemma 2's image embeddings against sentence-transformers.

    python3 tests/visionembed.py ref ~/pinfer-models/dl/embeddinggemma-2 OUT
    python3 tests/visionembed.py check ./pinfer OUT model.pnf [model.pnf ...]
    python3 tests/visionembed.py ladder ./pinfer SET f32-tower.pnf arm.pnf [...]

`ref` needs torch, transformers and sentence-transformers (>= 6.1, the
model card's requirement); `check`, which make check-vision runs, needs
neither. `ref` writes, once:

  img/<name>.ppm   the pictures, binary PPM
  embed.json       per input - an image alone, a caption with the query
                   prompt, a document with an image in it - the unit-norm
                   768-dimensional vector sentence-transformers gives in
                   float32 with TF32 off, and the token ids it fed the model

An image alone is <bos> <|image> (one <|image|> per pooled cell) <image|>
<eos>, with no prompt: the card says to pass images without one. An image
inside text is where the text's <|image|> was, which is how the card writes
interleaving and what `pinfer embed` takes.

`check` asks pinfer for the same inputs through the CLI a user has
(`pinfer embed model "text" --image F`) and reports, per file, the cosine of
each vector to its reference, and the retrieval a user would see: for each
caption, the picture it ranks first, which must be the reference's. A wiring
mistake - an image row in the wrong place, the PLE or the pooling reading the
wrong positions - costs most of the cosine; quantisation costs a few
thousandths. Exit status 1 on a failure.

Standard library only for `check`.
"""
import json
import os
import subprocess
import sys

# The least cosine to sentence-transformers' float32 vector, per file kind:
# an f32 tower over the shipped q8_0 text tower, and any quantized tower.
# Measured (2026-10-16, avx2): EmbeddingGemma 2 with an f32 tower 0.99996 at
# worst on the images below, the text tower's own q8_0 + q6_k embedding
# 0.99963 on text (models.json); the limits leave room for those and for a
# quantized tower's own few thousandths, and a wiring mistake is far below.
MIN_COS = {"f32": 0.999, "q": 0.99}

# name, the matplotlib sample it is made from (tests/visionref.py's), size
IMAGES = [("hopper", "grace_hopper.jpg", (512, 600)),
          ("present", "Minduka_Present_Blue_Pack.png", (480, 480)),
          ("logo", "logo2.png", (800, 240))]
CAPTIONS = [("hopper", "an elderly woman in a dark naval uniform in front of a flag"),
            ("present", "a blue gift box tied with a silver ribbon"),
            ("logo", "the word matplotlib in a software logo")]
QUERY = "task: search result | query: "
BOTH = ("hopper", "A portrait photograph. <|image|>")


def inputs():
    """(kind, text or None, image name or None), in a fixed order."""
    out = [("image", None, n) for n, _, _ in IMAGES]
    out += [("text", QUERY + c, None) for _, c in CAPTIONS]
    out.append(("both", BOTH[1], BOTH[0]))
    return out


def ref(hf_dir, out_dir):
    import numpy as np
    import torch
    from PIL import Image
    from sentence_transformers import SentenceTransformer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from visionref import SAMPLES, make_image, write_ppm
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(os.path.join(out_dir, "img"), exist_ok=True)
    pics = {}
    for name, src, size in IMAGES:
        p = os.path.join(out_dir, "img", name + ".ppm")
        write_ppm(p, make_image(os.path.join(SAMPLES, src), size))
        pics[name] = Image.open(p).convert("RGB")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = SentenceTransformer(hf_dir, device=dev, model_kwargs={"dtype": torch.float32},
                            config_kwargs={"audio_config": None})
    rows = []
    for kind, text, img in inputs():
        x = text if kind == "text" else {"image": pics[img]} if kind == "image" \
            else {"text": text, "image": pics[img]}
        ids = m.preprocess([x])["input_ids"][0].tolist()
        v = m.encode([x], normalize_embeddings=True, convert_to_numpy=True)[0]
        rows.append(dict(kind=kind, text=text, image=img, ids=ids,
                         vector=[round(float(a), 7) for a in np.asarray(v, np.float64)]))
        print("%s %s: %d tokens" % (kind, img or text[:40], len(ids)), file=sys.stderr)
    with open(os.path.join(out_dir, "embed.json"), "w") as f:
        json.dump({"checkpoint": os.path.basename(os.path.abspath(hf_dir)), "inputs": rows}, f)


def cos(a, b):
    num = sum(x * y for x, y in zip(a, b))
    da = sum(x * x for x in a) ** 0.5
    db = sum(y * y for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


def embed(pinfer, model, args):
    r = subprocess.run([pinfer, "embed", model, "-t", os.environ.get("VE_THREADS", "4")] + args,
                       capture_output=True,
                       encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError((r.stderr.strip().splitlines() or ["no output"])[-1])
    return [json.loads(l) for l in r.stdout.splitlines() if l.strip()]


def check(pinfer, out_dir, models):
    ref_rows = json.load(open(os.path.join(out_dir, "embed.json")))["inputs"]
    img = lambda n: os.path.join(out_dir, "img", n + ".ppm")
    bad = 0
    for model in models:
        kind = "f32" if "f32" in os.path.basename(model) else "q"
        name = os.path.basename(model)
        info = subprocess.run([pinfer, "info", model], capture_output=True, encoding="utf-8",
                              errors="replace")
        if "v.n_layers" not in info.stdout + info.stderr:
            print("skip %s: no vision tower in the file" % name)
            continue
        try:
            got = []
            for r in ref_rows:
                if r["kind"] == "image":
                    got += embed(pinfer, model, ["--image", img(r["image"])])
                elif r["kind"] == "text":
                    got += embed(pinfer, model, [r["text"]])
                else:
                    got += embed(pinfer, model, [r["text"], "--image", img(r["image"])])
        except RuntimeError as e:
            print("FAIL %s: pinfer embed: %s" % (name, e))
            bad += 1
            continue
        worst = min(cos(g, r["vector"]) for g, r in zip(got, ref_rows))
        each = " ".join("%s %.5f" % (r["image"] or r["kind"], cos(g, r["vector"]))
                        for g, r in zip(got, ref_rows))
        # text to image: each caption's best picture, by pinfer and by the reference
        pics = [(r["image"], g, r["vector"]) for g, r in zip(got, ref_rows) if r["kind"] == "image"]
        flips = 0
        for g, r in zip(got, ref_rows):
            if r["kind"] != "text":
                continue
            mine = max(pics, key=lambda p: cos(g, p[1]))[0]
            theirs = max(pics, key=lambda p: cos(r["vector"], p[2]))[0]
            flips += mine != theirs
        ok = worst >= MIN_COS[kind] and not flips
        bad += not ok
        print("%s %s: least cosine %.5f (limit %.3f), %d caption(s) rank another picture "
              "first; %s" % ("ok  " if ok else "FAIL", name, worst, MIN_COS[kind], flips, each))
        bad += serve_check(pinfer, model, ref_rows, got, img)
    print("visionembed: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


def serve_check(pinfer, model, ref_rows, got, img):
    """The same inputs through `pinfer serve`'s /v1/embeddings as content
    parts - a picture alone as one image_url part, the interleaved one as an
    array of parts, all in one request - which must give the CLI's vectors,
    and the refusals around them."""
    import urllib.error
    import urllib.request
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from visionserve import Server, data_url
    name = os.path.basename(model)
    part = lambda n: {"type": "image_url", "image_url": {"url": data_url(img(n))}}
    items = []
    for r in ref_rows:
        if r["kind"] == "image":
            items.append(part(r["image"]))
        elif r["kind"] == "text":
            items.append(r["text"])
        else:
            pre, post = r["text"].split("<|image|>")
            items.append([{"type": "text", "text": pre}, part(r["image"])]
                         + ([{"type": "text", "text": post}] if post else []))
    s = Server(pinfer, model, None)

    def post(body):
        q = urllib.request.Request(s.url + "/v1/embeddings", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        try:
            return 200, json.loads(urllib.request.urlopen(q, timeout=900).read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    bad = 0
    try:
        code, j = post({"input": items})
        if code != 200:
            print("FAIL %s serve: %d %r" % (name, code, j))
            return 1
        vec = [d["embedding"] for d in j["data"]]
        worst = min(cos(a, b) for a, b in zip(vec, got))
        if len(vec) != len(got) or worst < 0.9999999:
            print("FAIL %s serve: %d vectors, least cosine %.8f to the CLI's" % (name, len(vec), worst))
            bad += 1
        else:
            print("ok   %s serve: %d inputs in one request, the CLI's vectors (least cosine "
                  "%.8f)" % (name, len(vec), worst))
        for what, body, want in (
                ("text-only form unchanged", {"input": ["hello", "world"]}, 200),
                ("an empty part list", {"input": [[]]}, 400),
                ("a part of no known type", {"input": [{"type": "audio"}]}, 400),
                ("an http image", {"input": [{"type": "image_url",
                                              "image_url": {"url": "http://x/y.jpg"}}]}, 400)):
            code, j = post(body)
            ok = code == want
            bad += not ok
            print("%s %s serve %s: %d %s" % ("ok  " if ok else "FAIL", name, what, code,
                                             (j.get("error") or {}).get("message", "")[:90]))
    finally:
        s.close()
    return bad


def coco_captions(set_dir, items):
    """COCO val2014's own captions (CC BY 4.0) of the set's photographs, from
    the annotations tests/visionset.py downloaded: {file: [caption, ...]}."""
    import re
    import zipfile
    zp = os.path.join(set_dir, "dl", "annotations_trainval2014.zip")
    with zipfile.ZipFile(zp) as z:
        ann = json.loads(z.read("annotations/captions_val2014.json"))
    by_id = {}
    for a in ann["annotations"]:
        by_id.setdefault(a["image_id"], []).append(a["caption"].strip())
    out = {}
    for it in items:
        m = re.search(r"COCO_val2014_0*(\d+)\.jpg", it.get("source", ""))
        if it["category"] == "photo" and m and int(m.group(1)) in by_id:
            out[it["file"]] = by_id[int(m.group(1))]
    return out


def ladder(pinfer, set_dir, ref_pnf, arms):
    """A tower's quantisation measured on what the vectors are for: every
    picture of tests/visionset.py's set through each arm and through the f32
    tower (ref_pnf), the cosine of each to its f32 vector, and text to image
    retrieval - each COCO caption of the 66 photographs, and the line of
    text of each rendered OCR picture, as a query (the card's query prompt)
    against all 220 pictures - by top-1 agreement with the f32 tower and by
    recall@1 and @5 of the right picture."""
    items = [json.loads(l) for l in open(os.path.join(set_dir, "set.jsonl")) if l.strip()]
    caps = coco_captions(set_dir, items)
    queries = [(f, c) for f, cs in caps.items() for c in cs]
    texts = {}
    for it in items:
        if it["category"] == "ocr":
            texts.setdefault(it["text"], []).append(it["file"])
    queries += [(fs[0], "a picture of the words \"%s\"" % t) for t, fs in texts.items() if len(fs) == 1]
    imgs = [it["file"] for it in items]

    def vectors(model):
        v = []
        for i in range(0, len(imgs), 16):          # the CLI's most images a call
            args = []
            for f in imgs[i:i + 16]:
                args += ["--image", os.path.join(set_dir, "img", f)]
            v += embed(pinfer, model, args)
        q = embed(pinfer, model, [QUERY + t for _, t in queries])
        return v, q

    def rank(qv, gallery):
        return sorted(range(len(gallery)), key=lambda i: -cos(qv, gallery[i]))

    rv, rq = vectors(ref_pnf)
    ref_top = [rank(q, rv) for q in rq]
    truth = [imgs.index(f) for f, _ in queries]
    print("%d pictures, %d queries (%d captions of %d photographs, %d OCR lines)"
          % (len(imgs), len(queries), sum(len(c) for c in caps.values()), len(caps),
             len(queries) - sum(len(c) for c in caps.values())))
    print("%-28s %10s %10s %8s %6s %6s" % ("arm", "min cos", "mean cos", "top-1=", "R@1", "R@5"))
    for arm in [ref_pnf] + arms:
        v, q = (rv, rq) if arm == ref_pnf else vectors(arm)
        cs = [cos(a, b) for a, b in zip(v, rv)]
        tops = [rank(x, v) for x in q]
        agree = sum(t[0] == r[0] for t, r in zip(tops, ref_top))
        r1 = sum(t[0] == g for t, g in zip(tops, truth))
        r5 = sum(g in t[:5] for t, g in zip(tops, truth))
        print("%-28s %10.5f %10.5f %5d/%d %5.1f%% %5.1f%%" % (
            os.path.basename(arm), min(cs), sum(cs) / len(cs), agree, len(q),
            100.0 * r1 / len(q), 100.0 * r5 / len(q)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "ref":
        ref(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 5 and sys.argv[1] == "check":
        sys.exit(check(sys.argv[2], sys.argv[3], sys.argv[4:]))
    elif len(sys.argv) >= 6 and sys.argv[1] == "ladder":
        ladder(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    else:
        sys.exit(__doc__)
