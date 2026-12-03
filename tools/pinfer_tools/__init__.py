"""pinfer-tools: the converter and the validation tools for pinfer.

Conversion lives here rather than in the engine: numpy's fp16 is correct
including subnormals, safetensors and gguf are a pip install away, and the
LoRA/steering pipeline is Python regardless. The engine reads one file format
and never learns what a checkpoint looks like.
"""
__version__ = "0.3.0"  # = PINFER_VERSION in core/version.h; make check-version
