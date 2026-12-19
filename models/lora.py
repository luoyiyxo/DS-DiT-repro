"""Minimal dependency-free LoRA for the custom DSDiT.

Wraps frozen nn.Linear targets (attention qkv / proj) with a low-rank delta.
B is zero-initialised so the wrapped model starts exactly equal to the base.
A global per-module `active` flag lets us toggle the adapter off to obtain the
frozen reference forward (GDPO's pi_ref) while sharing one set of base weights.

LoRA params are kept in fp32 for stable AdamW updates even though the base runs
in bf16; the delta is computed in fp32 and cast back to the base dtype.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        self.active = True
        self.out_dtype = base.weight.dtype
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        if self.active and self.rank > 0:
            delta = (x.float() @ self.lora_A.T @ self.lora_B.T) * self.scaling
            out = out + delta.to(out.dtype)
        return out


def inject_lora(model, rank=8, alpha=16, targets=("attn.qkv", "attn.proj")):
    replaced = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(name.endswith(t) for t in targets):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(module, rank, alpha))
        replaced.append(name)
    return replaced


def lora_parameters(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]


def set_lora_active(model, flag: bool):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.active = flag


def lora_state_dict(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}