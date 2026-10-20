"""Dequantise a GGUF into a bf16 HF checkpoint vLLM can load (research only):
the weights are the GGUF's own, which is what the shipped .pnf was built from."""
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

gguf, out = sys.argv[1], sys.argv[2]
d, f = gguf.rsplit("/", 1)
tok = AutoTokenizer.from_pretrained(d, gguf_file=f)
m = AutoModelForCausalLM.from_pretrained(d, gguf_file=f, dtype=torch.bfloat16)
import os
from safetensors.torch import save_file
os.makedirs(out, exist_ok=True)
sd = {k: v.contiguous().to(torch.bfloat16) for k, v in m.state_dict().items()}
if getattr(m.config, "tie_word_embeddings", False):
    sd.pop("lm_head.weight", None)
save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
cfg = m.config
if hasattr(cfg, "quantization_config"):
    del cfg.quantization_config
cfg.torch_dtype = "bfloat16"
cfg.save_pretrained(out)
tok.save_pretrained(out)
print("saved", out, m.config.architectures)
