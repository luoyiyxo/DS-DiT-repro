"""Context object for GRPO post-training of the DS-DiT PLW gate.

Two modes:

  sample : w ~ Dirichlet(kappa * softmax(logits)); only w is stored (8 KB/call).
           Runs entirely under no_grad, so a rollout keeps no graph.
  replay : re-run the same trajectory with the stored w, recompute
           log pi(w) with grad on the gate MLP *only* (input detached) and
           immediately call backward with scale = -advantage / n_decisions.
           Peak graph is one call (~10 MB), not the whole trajectory.

The gate is deterministic at inference (ctx=None), and E[w] = softmax(logits),
so the post-trained model uses exactly the same inference path as the baseline.
"""
from __future__ import annotations

import torch


class GateCtx:
    def __init__(self, kappa: float = 8.0, mode: str = "sample",
                 weights: dict | None = None, scale: float = 0.0):
        self.kappa = float(kappa)
        self.mode = mode
        self.weights = {} if weights is None else weights
        self.scale = float(scale)     # -advantage / n_decisions (replay only)
        self.step = 0                 # denoising step index, set by the sampler
        self.block = 0                # block index, set by DSDiT.forward
        self.logp_mean = 0.0          # bookkeeping only

    def key(self):
        return (self.step, self.block)

    def record(self, w: torch.Tensor) -> None:
        self.weights[self.key()] = w

    def logp_backward(self, logp: torch.Tensor) -> None:
        n = logp.numel()
        (logp.sum() * (self.scale / max(n, 1))).backward()
        self.logp_mean += float(logp.detach().mean())

    def __repr__(self) -> str:
        return f"GateCtx(mode={self.mode}, kappa={self.kappa}, stored={len(self.weights)})"
