"""pinfer's two penalties as a vLLM (model runner V2) logits processor, so a
GPU run samples the way core/sampler.c does:

- presence: a flat subtraction from every id generated so far, over the whole
  generation, reasoning and the forced close included (vLLM's own presence
  penalty sees only this request's outputs, so a continuation after a forced
  close would forget the reasoning it is continuing);
- repeat: a ratio on every distinct id of the context, the prompt with its
  template's tokens and everything generated, once each, as core/sampler.c
  counts it since abf776c (and transformers and vLLM before it); held off
  while the reasoning block is open (the set still filling). The runs of
  2026-10-19/20 used this file as of 19299a6, whose ratio was over the last
  256 generated ids, once per occurrence, as the sampler then had it;
- repeat first, then presence, both before temperature, as pn_sample does.

A request opts in with SamplingParams.extra_args["pn"] = {
  "pres": float, "rep": float, "n_prefix": int (generated ids already at the
  end of the prompt), "in_block": bool (block open at the first output),
  "close": [ids] }. The vLLM built-in penalties stay at their neutral values.
"""
from __future__ import annotations

import numpy as np
import torch
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor


class PinferPenalty(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.rs = req_states
        n = req_states.max_num_reqs
        self.V = req_states.vocab_size
        self.active = np.zeros(n, dtype=bool)
        self.pres = np.zeros(n, dtype=np.float32)
        self.rep = np.ones(n, dtype=np.float32)
        self.npre = np.zeros(n, dtype=np.int64)
        self.inblk = np.zeros(n, dtype=bool)
        self.close = np.full(n, -1, dtype=np.int64)
        self.dev = req_states.device

    @classmethod
    def validate_params(cls, sampling_params):
        return None

    def add_request(self, req_idx, sampling_params):
        ea = sampling_params.extra_args or {}
        cfg = ea.get("pn")
        if not cfg:
            self.active[req_idx] = False
            return False
        self.active[req_idx] = True
        self.pres[req_idx] = cfg.get("pres", 0.0)
        self.rep[req_idx] = cfg.get("rep", 1.0)
        self.npre[req_idx] = cfg.get("n_prefix", 0)
        self.inblk[req_idx] = bool(cfg.get("in_block", False))
        c = cfg.get("close") or []
        self.close[req_idx] = c[-1] if c else -1
        return True

    def apply(self, logits, ctx):
        slots_np = ctx.idx_mapping_np
        act = np.nonzero(self.active[slots_np])[0]
        if len(act) == 0:
            return logits
        sl_np = slots_np[act]
        dev = logits.device
        rows = torch.as_tensor(act, device=dev)
        sl = torch.as_tensor(sl_np, device=dev)
        start_np = self.rs.prompt_len.np[sl_np].astype(np.int64) - self.npre[sl_np]
        upper = ctx.seq_lens_upper_bound_np[act].astype(np.int64)
        L = int(max(1, (upper - start_np).max()))
        start = torch.as_tensor(start_np, device=dev)
        total = self.rs.total_len.gpu[sl].long()
        allt = self.rs.all_token_ids.gpu
        idx = start[:, None] + torch.arange(L, device=dev)[None, :]
        valid = idx < total[:, None]
        toks = allt[sl[:, None], idx.clamp(max=allt.shape[1] - 1)].long()
        V = self.V
        toks = torch.where(valid, toks, torch.full_like(toks, V))
        sub = logits[rows]

        rep_np = self.rep[sl_np]
        if (rep_np != 1.0).any():
            close = torch.as_tensor(self.close[sl_np], device=dev)
            closed = (toks == close[:, None]).any(1)     # in what was generated
            inb = torch.as_tensor(self.inblk[sl_np], device=dev) & ~closed
            # the context: every id from the prompt's first on, once each
            Lc = int(max(1, upper.max()))
            cidx = torch.arange(Lc, device=dev)[None, :].expand(len(act), Lc)
            cvalid = cidx < total[:, None]
            ct = allt[sl[:, None], cidx.clamp(max=allt.shape[1] - 1)].long()
            ct = torch.where(cvalid, ct, torch.full_like(ct, V))
            seen = torch.zeros(len(act), V + 1, dtype=torch.bool, device=dev)
            seen.scatter_(1, ct, True)
            r = torch.as_tensor(rep_np, device=dev)
            use = (r != 1.0) & ~inb
            pen = torch.where(sub > 0, sub / r[:, None], sub * r[:, None])
            sub = torch.where(use[:, None] & seen[:, :V], pen, sub)

        pres = torch.as_tensor(self.pres[sl_np], device=dev)
        if (self.pres[sl_np] != 0).any():
            mask = torch.zeros(len(act), V + 1, dtype=torch.bool, device=dev)
            mask.scatter_(1, toks, True)
            sub = sub - pres[:, None] * mask[:, :V].float()
        logits[rows] = sub
        return logits
