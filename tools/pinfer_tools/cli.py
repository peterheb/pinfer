"""pinfer-tools: convert models into .pnf, and check that the result is right.

Conversion is offline and in Python on purpose (SPEC section 9): numpy has
correct fp16, the quantization decisions are easier to see here than in C, and
the same package does the validation tooling the engine is checked against.
"""
from __future__ import annotations

import argparse
import os
import sys

from . import pnf


def _fail(msg):
    raise SystemExit(msg)


def _meta(items, **named):
    """--meta KEY=VALUE, plus the options that are a metadata key with a flag
    of their own. Both go in the same dict, which wins over what the card and
    the file said."""
    out = dict(kv.split("=", 1) if "=" in kv else
               _fail("--meta %r: expected KEY=VALUE" % kv) for kv in items)
    for k, v in named.items():
        if v:
            out.setdefault(k, v)
    return out


def _load_equalize(path):
    import numpy as np
    with np.load(path) as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def _load_imatrix(path):
    import numpy as np
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _type(s):
    from .convert import parse_type
    return parse_type(s)


def _arch_of(model):
    """The architecture of a .pnf, or of an HF directory's config.json."""
    import json
    import os
    if os.path.isdir(model):
        cfg = json.load(open(os.path.join(model, "config.json")))
        from .convert import detect_arch
        return detect_arch(cfg)
    p = pnf.Pnf(model)
    arch = p.arch
    p.close()
    return arch


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pinfer-tools", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="checkpoint or GGUF -> .pnf")
    c.add_argument("input", help="an HF checkpoint directory or a .gguf file")
    c.add_argument("output")
    c.add_argument("--type", default="q4_1", help="q4_1 (default), q8_0, q4_k, "
                   "q6_k or q4_0: how much of a GGUF's own quantization to carry. "
                   "q4_1 repacks both K-quants down; q4_k keeps Q4_K super-blocks "
                   "whole; q6_k keeps Q6_K as well; q4_0 keeps a Q4_0 source's blocks "
                   "at 18 bytes per 32 weights instead of q4_1's 20, for the identical "
                   "integers. q4_0 is a passthrough with no encoder at all; the "
                   "K-quants have one (kquant.py) for a checkpoint source")
    c.add_argument("--lmhead", default=None, help="type for the output projection "
                   "(default q8_0 in a q4_1 build; from a GGUF, whatever the source chose)")
    c.add_argument("--embed", default=None, help="type for the token embedding")
    c.add_argument("--ple", default=None, help="type for Gemma 4's per-layer token table "
                   "(default: --type)")
    c.add_argument("--imatrix", default=None, metavar="FILE.npz",
                   help="importance matrix from `pinfer-tools imatrix`, used by the "
                        "Q4_K/Q6_K encoders (--type q4_k from a checkpoint)")
    c.add_argument("--equalize", default=None, metavar="FILE.npz",
                   help="ModernBERT: per-channel activation maxima from "
                        "tests/mmbertcalib.py, folded into the weights before they are "
                        "quantized (exact in fp32; README, \"mmBERT-small\")")
    c.add_argument("--kv-f32", action="store_true",
                   help="ModernBERT: K and V in fp32 rather than the fp16 cache, for the "
                        "build held to fp64 transformers (make check-mmbert-convert); "
                        "shipped files leave it off")
    c.add_argument("--promote", default=None, metavar="CLASSES",
                   help="per-layer matrix classes a q4_1 build carries at q8_0, "
                        "comma-separated: --promote wv,w_down. Those two carry most "
                        "of what q4_1 costs (measured; see Options.promote) for "
                        "11-15%% of the bytes. Checkpoint sources only")
    c.add_argument("--vision-type", default="q8_0",
                   help="a checkpoint with a vision tower (Qwen3.5): the type of the "
                        "tower's matrices, f32, q8_0 (default), q6_k or q4_k; none "
                        "leaves the tower out and writes the text-only file")
    c.add_argument("--vision-patch-type", default=None,
                   help="the patch embedding's type (default: --vision-type)")
    c.add_argument("--vision-merger-type", default=None,
                   help="the merger's two matrices' type (default: --vision-type)")
    c.add_argument("--vision-tokens", type=int, default=None, metavar="N",
                   help="the image-token budget written into the file, the most "
                        "tokens one image is resized to (default: the converter's)")
    c.add_argument("--device", default=None, choices=("auto", "cpu", "cuda"),
                   help="where the K-quant search runs: auto (default; CUDA if PyTorch "
                   "has it, else numpy), cpu, or cuda. The bytes written are the same. "
                   "Also PINFER_DEVICE")
    c.add_argument("--name", default=None)
    c.add_argument("--max-seq", type=int, default=0, help="override max_seq_len")
    c.add_argument("--revision", default=None, metavar="SHA",
                   help="the commit the checkpoint was downloaded at; found by itself "
                        "when huggingface_hub's download cache is still beside it")
    c.add_argument("--source", default=None, metavar="ORG/NAME",
                   help="the repo this came from, for the metadata table; the converter "
                        "only finds it by itself when the checkpoint records one")
    c.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE",
                   help="a metadata entry written into the file (repeatable): licence, "
                        "credit, source repo, ... - read back by `pinfer info` and -v. "
                        "A key given here wins over whatever the card said")

    rt = sub.add_parser("retag", help="rewrite an existing .pnf's params and metadata, "
                        "copying the weights through untouched")
    rt.add_argument("input", help="the .pnf to read")
    rt.add_argument("output")
    rt.add_argument("--from", dest="src", default=None, metavar="DIR_OR_GGUF",
                    help="the checkpoint or GGUF to re-read the generation config and "
                         "the model card from (default: what the file already says)")
    rt.add_argument("--revision", default=None, metavar="SHA",
                    help="the commit the source was downloaded at")
    rt.add_argument("--source", default=None, metavar="ORG/NAME",
                    help="the repo this came from, for the metadata table")
    rt.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE",
                    help="a metadata entry, which wins over what the file and the "
                         "card say (repeatable)")
    rt.add_argument("--name", default=None,
                    help="the model name in the header, for a file whose conversion "
                         "wrote none (default: the file's own)")
    rt.add_argument("--vision-tokens", type=int, default=None, metavar="N",
                    help="the image budget a file with a vision tower carries "
                         "(v.max_tokens), as convert's --vision-tokens writes it, for a "
                         "file whose family's measured budget has changed since it was "
                         "converted (default: the file's own)")

    i = sub.add_parser("info", help="header, params, tensor table, tokenizer; "
                       "also reads a .pnv or a .pna")
    i.add_argument("model", help="a .pnf, .pnv or .pna")
    i.add_argument("--digests", action="store_true", help="add per-tensor sha256")

    cm = sub.add_parser("compare", help="two .pnf files tensor by tensor, in float")
    cm.add_argument("a")
    cm.add_argument("b")
    cm.add_argument("--rows", type=int, default=64, help="rows per tensor to compare")

    im = sub.add_parser("imatrix", help="importance matrix for the K-quant encoders: the mean "
                        "squared input activation per column of every matrix, over a text")
    im.add_argument("model", help="a .pnf (its tokenizer is used); weights come from --hf-dir")
    im.add_argument("text", help="the calibration text (NOT the text you measure perplexity on)")
    im.add_argument("-o", "--out", required=True, help="output .npz")
    im.add_argument("--hf-dir", required=True, help="the bf16 checkpoint to run the reference on")
    im.add_argument("--hf-config", default=None, help="checkpoint dir for the RoPE band (see ref)")
    im.add_argument("--chunk", type=int, default=512)
    im.add_argument("--chunks", type=int, default=32, help="how many chunks of --chunk tokens")
    im.add_argument("--pinfer", default="./pinfer", help="the engine binary, for tokenizing")
    im.add_argument("--device", default=None, choices=("auto", "cpu", "cuda"),
                    help="where the reference's float64 matmuls run: auto (default; CUDA "
                    "if PyTorch has it, else numpy), cpu, or cuda. Also PINFER_DEVICE")

    vr = sub.add_parser("vision-ref", add_help=False,
                        help="the numpy reference of a file's vision tower, on one PPM "
                             "(ref_qwen35_vision.py, ref_gemma4_vision.py, ref_lfm2_vision.py "
                             "or ref_lfm3_vision.py, by the file's arch and v.tower; --help "
                             "for its flags)")
    vr.add_argument("rest", nargs=argparse.REMAINDER)

    r = sub.add_parser("ref", help="the float64 numpy reference forward")
    r.add_argument("model", help="a .pnf, or an HF directory with --arch")
    r.add_argument("--ids", required=True, help="comma-separated token ids")
    r.add_argument("--top", type=int, default=5)
    r.add_argument("--arch", default=None,
                   help="llama, spark, lfm2, qwen35 or cohere (default: the .pnf's arch)")
    r.add_argument("--hf-dir", default=None, help="run from the bf16 checkpoint instead "
                   "of the .pnf's quantized weights")
    r.add_argument("--hf-config", default=None, metavar="DIR",
                   help="take the RoPE band from this checkpoint's config.json "
                        "rather than from the .pnf, and fail if the two "
                        "disagree. Without it the reference rotates with what "
                        "the converter wrote, which cannot catch a converter "
                        "that read the config wrong")
    r.add_argument("--save-logits", default=None, help="write the final logits as .npy")
    r.add_argument("--all", dest="all_logits", action="store_true",
                   help="--save-logits writes every position, not just the last")
    r.add_argument("--hidden", default=None, metavar="FILE",
                   help="write the residual stream at every hook point as .npy, "
                        "[n_layers+1, T, hidden]; index l+1 is the stream after "
                        "layer l's FFN add (HF output_hidden_states[l+1])")
    r.add_argument("--steer", default=None, help="a .pnv to apply")
    r.add_argument("--steer-scale", type=float, default=1.0)
    r.add_argument("--lora", default=None, help="a .pna to apply")
    r.add_argument("--device", default=None, choices=("auto", "cpu", "cuda"),
                   help="where the float64 matmuls and attention run: auto (default; "
                   "CUDA if PyTorch has it, else numpy), cpu, or cuda. Results agree "
                   "to ~1e-14. Also PINFER_DEVICE")

    sv = sub.add_parser("steer", help="contrastive prompt pairs -> a .pnv steering vector")
    sv.add_argument("model", help="the .pnf the vector is for")
    sv.add_argument("-o", "--output", required=True)
    sv.add_argument("--pairs", default=None, help='[{"pos": "...", "neg": "..."}, ...]')
    sv.add_argument("--from-npy", default=None, help="a vector computed elsewhere")
    sv.add_argument("--layer", type=int, default=None, help="the layer --from-npy belongs to")
    sv.add_argument("--layers", default=None,
                    help="comma-separated layers to compute (default: all of them; "
                         "a few mid-depth layers is the usual choice)")
    sv.add_argument("--scale", type=float, default=1.0, help="the scale written into each entry")
    sv.add_argument("--pool", choices=("last", "mean"), default="last",
                    help="pool the hook point over the last token (default) or all of them")
    sv.add_argument("--pinfer", default=None, help="the engine binary used to tokenize")
    sv.add_argument("--norm", choices=("none", "unit", "residual"), default="none",
                    help="none (default), unit, or residual: rescale each layer's "
                         "vector to the mean length of the residual stream there, "
                         "so that one --steer-scale means the same at every depth")
    sv.add_argument("--report", default=None, metavar="FILE",
                    help="write the per-layer vector and residual norms as JSON")

    ss = sub.add_parser("steer-sweep", help="one vector, every layer, several "
                        "scales -> a CSV of length against damage")
    ss.add_argument("model", help="the .pnf the server is running")
    ss.add_argument("--server", default=None, help="e.g. http://127.0.0.1:8111")
    ss.add_argument("--pairs", default=None, help="the contrastive pairs; builds "
                    "the all-layers master vector when --from-pnv is not given")
    ss.add_argument("--from-pnv", default=None, help="an all-layers .pnv to slice")
    ss.add_argument("--prompts", default=None, help="held-out questions, a JSON list")
    ss.add_argument("--probes", default=None,
                    help='[{"prompt": "...", "answers": ["..."]}, ...]')
    ss.add_argument("--neutral", default=None, help="a text file for the perplexity")
    ss.add_argument("--scales", default="0.05,0.1,0.2,0.4")
    ss.add_argument("--layers", default=None, help="only these sliced vectors, by "
                    "name: l00,l07,middle,all (default: all of them)")
    ss.add_argument("--vec-dir", default="steer-vec", help="where the sliced .pnv "
                    "files are written")
    ss.add_argument("--server-vec-dir", default=None, help="the same directory as "
                    "the server sees it, when the server is on another machine")
    ss.add_argument("--push", dest="push_to", default=None, metavar="HOST:DIR",
                    help="scp the sliced vectors there first")
    ss.add_argument("--out", default="sweep.csv")
    ss.add_argument("--answers", default=None, help="every answer, as JSON lines")
    ss.add_argument("--max-tokens", type=int, default=200)
    ss.add_argument("--pool", choices=("last", "mean"), default="mean")
    ss.add_argument("--norm", choices=("none", "unit", "residual"), default="residual")
    ss.add_argument("--pinfer", default=None, help="the engine binary, for the template")
    ss.add_argument("--plot", default=None, metavar="PNG",
                    help="also draw length against damage, one line per vector")
    ss.add_argument("--from-csv", default=None,
                    help="skip the sweep and draw --plot from an existing CSV")

    el = sub.add_parser("export-lora", help="a PEFT adapter directory -> a .pna")
    el.add_argument("base", help="the base .pnf the adapter will run against")
    el.add_argument("adapter", help="a PEFT output directory")
    el.add_argument("-o", "--output", required=True)
    el.add_argument("--type", default="q8_0", help="q8_0 (default) or f32 for A and B")

    lt = sub.add_parser("lora-targets",
                        help="the PEFT target_modules a .pna can carry for this model")
    lt.add_argument("model", help="the base .pnf")

    eh = sub.add_parser("export-hf", help="a .pnf -> a bf16 HuggingFace directory")
    eh.add_argument("model", help="the .pnf to dequantize")
    eh.add_argument("out_dir")
    eh.add_argument("--ref", required=True,
                    help="the checkpoint directory to take config.json and the "
                         "tokenizer from")

    mg = sub.add_parser("merge", help="fold a PEFT adapter into a bf16 checkpoint")
    mg.add_argument("hf_dir")
    mg.add_argument("adapter")
    mg.add_argument("-o", "--output", required=True, help="the merged checkpoint directory")

    n = sub.add_parser("nllcmp", help="paired comparison of two ppl --dump-nll files")
    n.add_argument("a")
    n.add_argument("b")

    tc = sub.add_parser("template-check",
                        help="the C chat template against the checkpoint's Jinja, in token ids")
    tc.add_argument("model", help="the .pnf whose template id is under test")
    tc.add_argument("hf_dir", help="the checkpoint the template came from")
    tc.add_argument("--pinfer", default="./pinfer", help="the engine binary")
    tc.add_argument("--cases", type=int, default=0,
                    help="only the first N conversations (default: all of them)")
    tc.add_argument("--think", nargs="?", const="on", default="off",
                    choices=("off", "on", "both"),
                    help="enable_thinking, where the template reads it; `both` "
                         "runs every case with it off and then on, in one "
                         "process, since importing transformers is 2 s of a run")
    tc.add_argument("--effort", default=None, metavar="LEVEL",
                    help="reasoning_effort for every case (only \"low\" renders "
                         "anything, and only in Granite 4.2); a --think run "
                         "already adds its own low-effort cases")

    ob = sub.add_parser("ocr-compare", help="which OCR file reads your pages best, and how fast: "
                        "every page through every file, scored against your own text")
    ob.add_argument("pages", help="a directory of page images (png, jpg) and PDFs")
    ob.add_argument("models", nargs="*", metavar="model",
                    help="the OCR files to compare: .pnf files or directories of them "
                         "(default: ./models)")
    ob.add_argument("-o", "--out", default=None,
                    help="where the answers, scores.tsv and report.html go "
                         "(default: PAGES/ocr-compare)")
    ob.add_argument("--task", default="document",
                    help="the task each file reads a page with (default: document, the "
                         "whole page)")
    ob.add_argument("--prompt", action="append", default=[], metavar="FILE=TEXT",
                    help="the prompt for a file, by its name, in place of its task: for a "
                         "file that carries none. FILE=@PATH reads it from PATH, FILE= sends "
                         "no text: the picture alone, or the file's image.prompt where it "
                         "has one (repeatable)")
    ob.add_argument("--pinfer", default=None,
                    help="the engine binary (default: ./pinfer, else pinfer on the PATH)")
    ob.add_argument("--reference-url", default=None, metavar="URL",
                    help="for a page with no reference, ask this OpenAI-compatible endpoint "
                         "(OpenRouter, a `pinfer serve`) for a draft, saved beside the page as "
                         "PAGE.ref.md to correct. Nothing reaches the network without it")
    ob.add_argument("--reference-model", default=None, metavar="NAME",
                    help="the model that endpoint drafts with")
    ob.add_argument("--reference-key-env", default=None, metavar="VAR",
                    help="the environment variable holding that endpoint's API key")

    bb = sub.add_parser("bytebudget", help="where a .pnf's bytes go, and what decode reads")
    bb.add_argument("model")

    df = sub.add_parser("decodefit", help="fit decode time against bytes read")
    df.add_argument("--1b", dest="one_b", action="store_true")
    df.add_argument("--2b", dest="two_b", action="store_true")
    df.add_argument("--model", default=None, help="price a .pnf against the fit")

    a = ap.parse_args(argv)
    from . import accel
    accel.configure(getattr(a, "device", None))

    if a.cmd == "convert":
        from .convert import convert, Options
        opt = Options(wtype=_type(a.type),
                      lmhead=_type(a.lmhead) if a.lmhead else None,
                      embed=_type(a.embed) if a.embed else None,
                      ple=_type(a.ple) if a.ple else None,
                      name=a.name, max_seq=a.max_seq,
                      meta=_meta(a.meta, revision=a.revision), source=a.source,
                      promote=[x.strip() for x in a.promote.split(",") if x.strip()]
                      if a.promote else None,
                      imatrix=_load_imatrix(a.imatrix) if a.imatrix else None,
                      equalize=_load_equalize(a.equalize) if a.equalize else None,
                      kv_f32=a.kv_f32,
                      vision=None if a.vision_type == "none" else _type(a.vision_type),
                      vision_patch=_type(a.vision_patch_type) if a.vision_patch_type else None,
                      vision_merger=_type(a.vision_merger_type) if a.vision_merger_type
                      else None)
        if a.vision_tokens:
            opt.vision_tokens = a.vision_tokens
        if a.imatrix:
            opt.meta.setdefault("imatrix", os.path.basename(a.imatrix))
        convert(a.input, a.output, opt)
        return 0
    if a.cmd == "imatrix":
        import subprocess
        import numpy as np
        # one reference forward per architecture, the same dispatch `ref` makes
        arch = _arch_of(a.model)
        if arch == "spark":
            from . import ref_spark as ref_fwd
        elif arch == "lfm2":
            from . import ref_lfm2 as ref_fwd
        elif arch in (None, "llama"):
            from . import ref_llama as ref_fwd
        else:
            raise SystemExit("imatrix: no reference forward for arch %r yet" % arch)
        r = subprocess.run([a.pinfer, "tokenize", a.model, "--raw", "--file", a.text],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("tokenize failed: %s" % r.stderr.strip())
        ids = [int(t) for t in r.stdout.split()]
        sys.stderr.write("  %d tokens, %d chunks of %d\n" % (len(ids), min(a.chunks, len(ids) // a.chunk), a.chunk))
        im = ref_fwd.collect_imatrix(a.model, ids, hf_dir=a.hf_dir, chunk=a.chunk,
                                     max_chunks=a.chunks, hf_config=a.hf_config,
                                     log=lambda s: sys.stderr.write(s + "\n"))
        np.savez(a.out, **im)
        print("wrote %s: %d tensors" % (a.out, len(im)))
        return 0
    if a.cmd == "retag":
        from . import retag
        return retag.run(a.input, a.output, a.src, _meta(a.meta, revision=a.revision),
                         a.source, a.name, a.vision_tokens)
    if a.cmd == "info":
        from . import info
        info.run(a.model, a.digests)
        return 0
    if a.cmd == "compare":
        from . import compare
        return compare.run(a.a, a.b, a.rows)
    if a.cmd == "vision-ref":
        # the file's arch says whose tower it is, and an lfm2 file's v.tower
        # which of its two: LFM2.5-VL's SigLIP2 (0) or LFM3-VL's (1)
        from . import pnf as _pnf
        p = _pnf.Pnf(a.rest[0]) if a.rest and not a.rest[0].startswith("-") else None
        if p is not None and p.arch == "gemma4":
            from . import ref_gemma4_vision
            return ref_gemma4_vision.main(a.rest)
        if p is not None and p.arch == "lfm2":
            from . import ref_lfm2_vision, ref_lfm3_vision
            lfm3 = p.params.get("v.tower", 0) == ref_lfm3_vision.TOWER
            return (ref_lfm3_vision if lfm3 else ref_lfm2_vision).main(a.rest)
        from . import ref_qwen35_vision
        return ref_qwen35_vision.main(a.rest)
    if a.cmd == "ref":
        # one reference per architecture; the .pnf says which, or --arch does
        # when the weights are being read from an HF checkpoint.
        from . import ref_llama
        arch = a.arch or _arch_of(a.model)
        if arch == "lfm2":
            from . import ref_lfm2
            return ref_lfm2.run(a.model, a.ids, a.top, a.arch, a.hf_dir, a.save_logits,
                                a.steer, a.steer_scale, a.hidden, a.all_logits)
        if arch == "spark":
            from . import ref_spark
            return ref_spark.run(a.model, a.ids, a.top, a.arch, a.hf_dir, a.save_logits)
        if arch == "qwen35":
            from . import ref_qwen35
            return ref_qwen35.run(a.model, a.ids, a.top, a.arch, a.hf_dir,
                                  a.save_logits, a.all_logits)
        if arch == "cohere":
            from . import ref_cohere
            return ref_cohere.run(a.model, a.ids, a.top, a.arch, a.hf_dir,
                                  a.save_logits, a.all_logits)
        if arch not in (None, "llama"):
            raise SystemExit("ref: no reference forward for arch %r yet" % arch)
        return ref_llama.run(a.model, a.ids, a.top, a.arch, a.hf_dir, a.save_logits,
                             a.steer, a.steer_scale, a.lora, a.hidden, a.all_logits,
                             a.hf_config)
    if a.cmd == "steer":
        from . import steer
        return steer.run(a.model, a.output, a.pairs, a.from_npy, a.layer, a.layers,
                         a.scale, a.pool, a.pinfer, a.norm, a.report)
    if a.cmd == "steer-sweep":
        from . import steer_sweep
        return steer_sweep.run(a.model, a.server, a.pairs, a.from_pnv, a.prompts,
                               a.probes, a.neutral, a.scales, a.vec_dir,
                               a.server_vec_dir, a.push_to, a.out, a.answers,
                               a.max_tokens, a.pool, a.norm, a.layers, a.pinfer,
                               None, a.plot, a.from_csv)
    if a.cmd == "export-lora":
        from . import export_lora
        return export_lora.run(a.base, a.adapter, a.output, _type(a.type))
    if a.cmd == "lora-targets":
        from . import export_lora
        return export_lora.targets_run(a.model)
    if a.cmd == "export-hf":
        from . import export_hf
        return export_hf.run(a.model, a.out_dir, a.ref)
    if a.cmd == "merge":
        from . import merge
        return merge.run(a.hf_dir, a.adapter, a.output)
    if a.cmd == "nllcmp":
        from . import nllcmp
        return nllcmp.run(a.a, a.b)
    if a.cmd == "template-check":
        from . import template_check
        ref, bad = template_check.Reference(a.hf_dir), 0
        for think in {"off": [False], "on": [True], "both": [False, True]}[a.think]:
            bad |= template_check.run(a.model, a.hf_dir, a.pinfer, a.cases, think,
                                      a.effort, ref)
        return bad
    if a.cmd == "ocr-compare":
        from . import ocr_compare
        return ocr_compare.run(a.pages, a.models, a.out, a.task, a.prompt, a.pinfer,
                               a.reference_url, a.reference_model, a.reference_key_env)
    if a.cmd == "bytebudget":
        from . import bytebudget
        return bytebudget.run(a.model)
    if a.cmd == "decodefit":
        from . import decodefit
        return decodefit.run(a.one_b, a.two_b, a.model)
    return 1


if __name__ == "__main__":
    sys.exit(main())
