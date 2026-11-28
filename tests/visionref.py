"""The reference the text half of image input is checked against.

    ~/.venv-pinfer/bin/python tests/visionref.py ~/pinfer-models/dl/Qwen3.5-0.8B \
        ~/pinfer-models/tmp/vision/text
    PINFER_SAMPLES=.../matplotlib/mpl-data/sample_data \
        ~/pinfer-models/tmp/eg2-venv/bin/python tests/visionref.py \
        ~/pinfer-models/dl/gemma-4-E2B-it ~/pinfer-models/tmp/gemma-vision/text-e2b

Qwen3.5, North-Micro-Vision or Gemma 4, by the checkpoint's config. Gemma's
pictures are at fixed points of its own resize (IMAGES_GEMMA), its image
tokens take the next positions in line, and its rows go in between <|image>
and <image|>. North's are Qwen's pictures and Qwen's positions, and its
tower writes DeepStack's three more sets of rows beside the merged ones.

Needs torch and transformers; tests/visioncheck.py, which make check runs,
needs neither. For each case this writes what transformers does with an image
and a prompt, with the vision tower's own output saved beside it:

  img/<name>.ppm      the pixels, binary PPM, already at a size the processor
                      leaves alone (both sides multiples of 32 and inside its
                      pixel budget), so nothing here depends on a resize
  emb/<digest>.emb    the vision tower's merged output for that image - the
                      rows that replace the pad tokens - which pinfer reads
                      through PN_IMAGE_EMBEDS instead of running an encoder
  cases.json          per case: the conversation, the expanded input ids,
                      the (t, h, w) position of every token, the top-k
                      log-probabilities at every position from the first image
                      on, and a greedy continuation

So pinfer's logits on (these embeddings + the prompt) against transformers'
on (the image + the prompt) test the text side alone: the positions, the
injection, the template and the expansion, with no encoder in the way.

The model runs in float32 with TF32 off, so the reference is the bf16
checkpoint's arithmetic and not the GPU's shortcuts; a float32 .pnf of the
same checkpoint is what it is compared with at a tight tolerance.

.emb layout, little-endian: "PNIE", u32 version (1), u32 n, gh, gw, hidden,
u64 digest, then n * hidden float32. The digest is FNV-1a 64 over the image's
u32 width, u32 height and its rgb bytes - the key core/image.c looks the file
up by. Version 2, for a tower with DeepStack, has a u32 count of its sets
after the digest and that many n * hidden blocks after the rows, in the order
the text model adds them.
"""
from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np

SAMPLES = os.environ.get("PINFER_SAMPLES") or os.path.join(
    os.path.dirname(np.__file__), "..", "matplotlib", "mpl-data", "sample_data")

# name, source file, (width, height): each a fixed point of the processor's
# smart_resize (multiples of 32, at least 65536 pixels). Three shapes - tall,
# square, and very wide - because the positions an image gets are a grid, and
# a square one cannot tell h from w.
IMAGES = [
    ("hopper", "grace_hopper.jpg", (384, 448)),     # 12 x 14 merged
    ("present", "Minduka_Present_Blue_Pack.png", (256, 256)),   # 8 x 8
    ("logo", "logo2.png", (544, 128)),              # 17 x 4
    # hopper's size and a different picture: the same pad tokens, which is
    # the case a prefix cache keyed on tokens alone gets wrong
    ("present_tall", "Minduka_Present_Blue_Pack.png", (384, 448)),
]
# The same four for Gemma 4, at fixed points of its processor's resize
# (both sides multiples of 48, and the largest such at the image's aspect
# under 280 tokens), which scales a small picture up rather than leaving it.
IMAGES_GEMMA = [
    ("hopper", "grace_hopper.jpg", (720, 864)),      # 15 x 18 pooled
    ("present", "Minduka_Present_Blue_Pack.png", (768, 768)),   # 16 x 16
    ("logo", "logo2.png", (1440, 432)),              # 30 x 9
    ("present_tall", "Minduka_Present_Blue_Pack.png", (720, 864)),
]


def fnv64(w, h, rgb):
    x = 0xcbf29ce484222325
    for b in struct.pack("<II", w, h) + rgb:
        x ^= b
        x = (x * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return x


def make_image(src, size):
    from PIL import Image
    im = Image.open(src)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    # center crop to the target's aspect, then resize
    w, h = im.size
    tw, th = size
    if w * th > h * tw:
        nw = h * tw // th
        im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = w * th // tw
        im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return im.resize(size, Image.LANCZOS)


def write_ppm(path, im):
    w, h = im.size
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(im.tobytes())


def read_ppm(path):
    from PIL import Image
    return Image.open(path).convert("RGB")


def cases():
    """Single images of each shape, two images in one turn, and an image in
    an earlier turn of a conversation, which is the case where the text after
    it resumes at a position that is not its slot across a turn boundary."""
    img = lambda n: {"type": "image", "image": n}
    txt = lambda t: {"type": "text", "text": t}
    return [
        ("hopper", [{"role": "user", "content": [img("hopper"), txt("Describe this picture in one sentence.")]}]),
        ("present_tall", [{"role": "user", "content": [img("present_tall"), txt("Describe this picture in one sentence.")]}]),
        ("present", [{"role": "user", "content": [img("present"), txt("What colour is the box?")]}]),
        ("logo", [{"role": "user", "content": [txt("Read the text in this image: "), img("logo")]}]),
        ("two", [{"role": "user", "content": [img("present"), img("hopper"),
                                              txt("Which of the two pictures is a photograph?")]}]),
        ("turns", [{"role": "user", "content": [img("hopper"), txt("Who might this be?")]},
                   {"role": "assistant", "content": "A naval officer in uniform, photographed in the 1980s."},
                   {"role": "user", "content": [txt("What colour is the background?")]}]),
    ]


def is_cohere(hf_dir):
    return json.load(open(os.path.join(hf_dir, "config.json"))).get("model_type") == "cohere_compass"


def processor(hf_dir):
    """AutoProcessor, or the same processor built from its PIL image half
    when torchvision is missing: AutoProcessor also loads the video
    processor, which needs torchvision, and nothing here is a video. North's
    is built that way always: its image half is Qwen2-VL's PIL processor,
    renamed, and only the token spellings differ."""
    from transformers import AutoProcessor, AutoTokenizer
    cohere = is_cohere(hf_dir)
    try:
        if cohere:
            raise ImportError("built by hand")
        return AutoProcessor.from_pretrained(hf_dir)
    except ImportError:
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import \
            Qwen2VLImageProcessorPil
        if cohere:
            from transformers.models.cohere_compass.processing_cohere_compass import \
                CohereCompassProcessor as Proc
            names = ("<|IMAGE_PAD|>", "<|VIDEO_PAD|>", "<|VISION_START|>", "<|VISION_END|>")
        else:
            from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor as Proc
            names = ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>")
        cfg = json.load(open(os.path.join(hf_dir, "preprocessor_config.json")))
        for k in ("processor_class", "image_processor_type"):
            cfg.pop(k, None)
        tpl = open(os.path.join(hf_dir, "chat_template.jinja")).read()
        tok = AutoTokenizer.from_pretrained(hf_dir)
        p = Proc.__new__(Proc)
        p.image_processor = Qwen2VLImageProcessorPil(**cfg)
        p.tokenizer = tok
        p.video_processor = None
        p.chat_template = tpl
        p.image_token, p.video_token, p.vision_start_token, p.vision_end_token = names
        p.image_token_id = tok.convert_tokens_to_ids(p.image_token)
        p.video_token_id = tok.convert_tokens_to_ids(p.video_token)
        p.vision_start_token_id = tok.convert_tokens_to_ids(p.vision_start_token)
        p.vision_end_token_id = tok.convert_tokens_to_ids(p.vision_end_token)
        return p


def image_features(model, enc, gemma):
    """Per image: its rows, the vision tower's output that replaces its pad
    tokens, the merged or pooled grid (gh, gw) they are in, and DeepStack's
    sets for it ([] for a tower without)."""
    if not gemma:
        thw = enc["image_grid_thw"].tolist()
        o = model.model.get_image_features(enc["pixel_values"], enc["image_grid_thw"])
        sizes = [len(f) for f in o.pooler_output]
        deep = [d.split(sizes) for d in (getattr(o, "deepstack_features", None) or ())]
        return [(f, g[1] // 2, g[2] // 2, [d[i] for d in deep])
                for i, (f, g) in enumerate(zip(o.pooler_output, thw))]
    feats = model.model.get_image_features(enc["pixel_values"],
                                           enc["image_position_ids"]).pooler_output
    out = []
    for f, pos in zip(feats, enc["image_position_ids"]):
        pos = pos[pos[:, 0] >= 0]
        pw, ph = int(pos[:, 0].max()) + 1, int(pos[:, 1].max()) + 1
        out.append((f, ph // 3, pw // 3, []))
    return out


def main(hf_dir, out_dir, top=5, n_gen=24):
    import torch
    from transformers import AutoModelForImageTextToText
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(os.path.join(out_dir, "img"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "emb"), exist_ok=True)
    proc = processor(hf_dir)
    # fusion_config: North's config asks for its Conv3d patch embedding as a
    # Linear, the same arithmetic; {} keeps the Conv3d the others run. And
    # North's text rotary as transformers 5.16.0 writes it, whatever is
    # installed (pinfer_tools/ref_cohere.py, use_516_rotary, says why)
    kw = dict(fusion_config={}) if is_cohere(hf_dir) else {}
    if is_cohere(hf_dir):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
        from pinfer_tools import ref_cohere
        ref_cohere.use_516_rotary()
    model = AutoModelForImageTextToText.from_pretrained(hf_dir, dtype=torch.float32,
                                                        **kw).to(dev).eval()
    cfg = model.config
    gemma = cfg.model_type == "gemma4"

    pics = {}
    for name, src, size in (IMAGES_GEMMA if gemma else IMAGES):
        path = os.path.join(out_dir, "img", name + ".ppm")
        write_ppm(path, make_image(os.path.join(SAMPLES, src), size))
        pics[name] = read_ppm(path)       # exactly the bytes pinfer reads

    out = []
    for name, msgs in cases():
        order = [p["image"] for m in msgs if isinstance(m["content"], list)
                 for p in m["content"] if p.get("type") == "image"]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = proc(text=[text], images=[pics[n] for n in order], return_tensors="pt").to(dev)
        with torch.no_grad():
            feats = image_features(model, enc, gemma)
            for n, (f, gh, gw, deep) in zip(order, feats):
                w, h = pics[n].size
                f2 = 16 * (3 if gemma else 2)
                assert (gh, gw) == (h // f2, w // f2), (n, gh, gw, "the processor resized it")
                d = fnv64(w, h, pics[n].tobytes())
                f = f.float().cpu().numpy()
                assert f.shape[0] == gh * gw
                with open(os.path.join(out_dir, "emb", "%016x.emb" % d), "wb") as fo:
                    hdr = struct.pack("<IIIIIQ", 2 if deep else 1, f.shape[0], gh, gw, f.shape[1], d)
                    fo.write(b"PNIE" + hdr + (struct.pack("<I", len(deep)) if deep else b""))
                    for x in [f] + [x.float().cpu().numpy() for x in deep]:
                        fo.write(np.ascontiguousarray(x, dtype="<f4").tobytes())
            if gemma:       # in line: an image's tokens are positions like any other
                pos = torch.arange(enc["input_ids"].shape[1])[None].expand(3, -1)
            else:
                pos, _ = model.model.get_rope_index(enc["input_ids"], enc["mm_token_type_ids"],
                                                    image_grid_thw=enc["image_grid_thw"])
                pos = pos[:, 0]
            logits = model(**enc).logits[0].float()
            lp = torch.log_softmax(logits, -1)
            gen = model.generate(**enc, max_new_tokens=n_gen, do_sample=False)
        ids = enc["input_ids"][0].tolist()
        first = ids.index(cfg.image_token_id)
        tops = []
        for p in range(first, len(ids)):
            v, i = torch.topk(lp[p], top)
            tops.append([i.tolist(), [round(x, 5) for x in v.tolist()]])
        # the answer as text, up to the stop: what pinfer prints for it
        greedy = gen[0, len(ids):].tolist()
        stops = {proc.tokenizer.convert_tokens_to_ids(t) for t in
                 (("<turn|>", "<eos>") if gemma else ("<|END_OF_TURN_TOKEN|>",)
                  if is_cohere(hf_dir) else ("<|im_end|>", "<|endoftext|>"))}
        cut = next((k for k, t in enumerate(greedy) if t in stops), len(greedy))
        out.append({
            "name": name,
            "messages": msgs,
            "input_ids": ids,
            "positions": pos.tolist(),
            "first": first,
            "top": tops,
            "greedy": greedy,
            "greedy_text": proc.tokenizer.decode(greedy[:cut]),
            "greedy_head_text": proc.tokenizer.decode(greedy[:min(cut, 8)]),
        })
        print("%s: %d tokens, %d image(s) %s, greedy %r" % (
            name, len(ids), len(order), [(gh, gw) for _, gh, gw, _ in feats],
            proc.tokenizer.decode(gen[0, len(ids):])), file=sys.stderr)
    with open(os.path.join(out_dir, "cases.json"), "w") as f:
        json.dump({"checkpoint": os.path.basename(os.path.abspath(hf_dir)),
                   "image_token_id": cfg.image_token_id, "cases": out}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
