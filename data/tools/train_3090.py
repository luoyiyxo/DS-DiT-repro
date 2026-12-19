"""Run the original train_sr.py on a single 24 GB GPU, without editing it.

The repo is untouched: this script only monkey-patches at runtime.

  * optimizer: 3.19B params + AdamW(fp32/bf16 states) needs >25 GB just for
    weights+grads+states, which does not fit in 24 GB. We swap in a
    memory-efficient optimizer:
        DSDIT_OPT=bnb       bitsandbytes AdamW8bit   (~16 GB total)
        DSDIT_OPT=adafactor torch.optim.Adafactor    (~12 GB total)  <-- default
        DSDIT_OPT=sgd       SGD + momentum            (~19 GB total)
        DSDIT_OPT=auto      adafactor -> bnb -> sgd (default)
  * DSDIT_GRAD_CKPT=1  wraps every DualJointBlock with gradient checkpointing
    (saves ~2-3 GB of activations at ~30% speed cost).

Run it exactly like train_sr.py, but under torchrun:

  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  DSDIT_OPT=auto \
  torchrun --nproc_per_node=1 --standalone data/tools/train_3090.py \
      --pretrained_model preset/models/stable-diffusion-3-medium/sd3_medium.safetensors \
      --hr_dir data/second_processed/train/HR \
      --lr_dir data/second_processed/train/LR_x8 \
      --ref_dir data/second_processed/train/Ref \
      --results_dir results --max_steps 200 --global_batch_size 1 ...
"""
import gc
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
# locally installed helper wheels (e.g. bitsandbytes) live here, not in the conda env
_PYLIBS = ROOT / "data" / "pylibs"
if _PYLIBS.is_dir():
    sys.path.insert(0, str(_PYLIBS))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402


def _factory(kind):
    if kind == "bnb":
        import bitsandbytes as bnb

        def make(params, lr, weight_decay):
            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
        return make, "bitsandbytes AdamW8bit"

    if kind == "adafactor":
        # built into torch>=2.6; stores only row/col factors (~50 MB for 3.19B params)
        def make(params, lr, weight_decay):
            # NOTE bf16 default eps1 is 0.0078, which freezes updates; use a tiny eps1.
            # Adafactor's effective step ~= param_rms * lr, so lr must be ~40x larger
            # than an AdamW lr to get comparable weight movement (see data/reports).
            return torch.optim.Adafactor(params, lr=lr, weight_decay=weight_decay,
                                         eps=(1e-16, 1e-3))
        return make, "Adafactor (eps1=1e-16)"

    if kind == "sgd":
        def make(params, lr, weight_decay):
            return torch.optim.SGD(params, lr=lr * 20, momentum=0.9,
                                   weight_decay=weight_decay)
        return make, "SGD+momentum (lr x20)"

    raise SystemExit(f"unknown DSDIT_OPT={kind}")


def _pick():
    want = os.environ.get("DSDIT_OPT", "auto")
    if want != "auto":
        return want
    # Adafactor is built into torch and is by far the smallest state (~50 MB);
    # 8-bit Adam still needs 2 bytes/param and OOMs on a 24 GB card.
    if hasattr(torch.optim, "Adafactor"):
        return "adafactor"
    try:
        import bitsandbytes  # noqa: F401
        return "bnb"
    except Exception as e:  # noqa: BLE001
        print(f"[train_3090] bitsandbytes unavailable ({type(e).__name__}: {e})")
    return "sgd"


def main():
    kind = _pick()
    make_opt, label = _factory(kind)
    torch.optim.AdamW = make_opt          # train_sr.py calls torch.optim.AdamW(...)
    print(f"[train_3090] optimizer = {label}", flush=True)

    # --- free the SD3 init dict: train_sr.py keeps it alive (~3.9 GiB) after init ---
    from models.dsdit_sr import DSDiT, DualJointBlock

    _orig_init = DSDiT._initialize_from_sd3

    def _init_and_free(self, sd, log_file=None):
        out = _orig_init(self, sd, log_file)
        try:
            sd.clear()
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[train_3090] SD3 init dict freed, allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
              flush=True)
        return out

    DSDiT._initialize_from_sd3 = _init_and_free

    # --- one-shot memory tracing around the first forward ---
    _orig_fwd = DSDiT.forward
    _seen = {"n": 0}

    def _fwd_mem(self, *a, **k):
        if _seen["n"] == 0:
            print(f"[train_3090] before forward: allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
                  flush=True)
        out = _orig_fwd(self, *a, **k)
        if _seen["n"] == 0:
            print(f"[train_3090] after  forward: allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
                  flush=True)
            _seen["n"] = 1
        return out

    DSDiT.forward = _fwd_mem

    if os.environ.get("DSDIT_GRAD_CKPT") == "1":
        orig = DualJointBlock.forward

        def ckpt_forward(self, x, lr, ref, c, ref_scale=1.0):
            return torch.utils.checkpoint.checkpoint(
                orig, self, x, lr, ref, c, ref_scale, use_reentrant=False)

        DualJointBlock.forward = ckpt_forward
        print("[train_3090] gradient checkpointing = ON", flush=True)
    else:
        print("[train_3090] gradient checkpointing = OFF", flush=True)

    print(f"[train_3090] cwd={os.getcwd()}", flush=True)
    if os.environ.get("DSDIT_DRY") == "1":
        print("[train_3090] dry run: patches applied, training NOT started", flush=True)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
        print(f"[train_3090] cuda={torch.cuda.is_available()} gpu_mem={mem:.1f} GB", flush=True)
        return
    runpy.run_path(str(ROOT / "train_sr.py"), run_name="__main__")


if __name__ == "__main__":
    main()
