"""Decoding step time for stock and fast, over batch sizes and history lengths, for one model.

MODEL=released   the trained LoopRes-Qwen3-1.7B
MODEL=0.6B|4B|8B Qwen3 shapes with random weights (speed and agreement only, there is no trained checkpoint)
HISTORY, BATCH   comma separated lists to override the defaults
"""

import os

import torch
from transformers import AutoTokenizer

import fastdecode  # noqa: F401
import fdbench

torch.cuda.set_per_process_memory_fraction(0.88)
name = os.environ.get("MODEL", "released")
histories = [int(x) for x in os.environ.get("HISTORY", "1000,4000,12000").split(",")]
batches = [int(x) for x in os.environ.get("BATCH", "1,2,4,8").split(",")]

if name == "released":
    model, label = fdbench.load_released(), "1.7B"
else:
    model, label = fdbench.build_random(name), name + " (random weights)"
params = sum(p.numel() for p in model.parameters()) / 1e9
print(f"MODEL {label} parameters={params:.2f}B", flush=True)

if name != "released":  # the trained model already has its agreement check in fp32_check.py
    torch.manual_seed(1)
    ids = torch.randint(1000, 100000, (2, 200), device="cuda")
    mask = torch.ones_like(ids)
    tokens, a = fdbench.logits_run(model, "stock", ids, mask, 64)
    _, b = fdbench.logits_run(model, "fast", ids, mask, tokens.shape[1], forced=tokens)
    agree, prob, rel, n = fdbench.compare(a, b)
    print(f"EQUIV {label}: top_choice_agreement={agree:.4f} relative_logit_error={rel:.1e} positions={n}", flush=True)

for history in histories:
    for batch in batches:
        for kind in ("stock", "fast"):
            ms, peak = fdbench.step_time(model, history, batch, kind)
            if ms is None:
                print(f"SWEEP {label} history={history} batch={batch} {kind}: out of memory", flush=True)
            else:
                print(f"SWEEP {label} history={history} batch={batch} {kind}: {ms:.1f} ms/step "
                      f"{1000 * batch / ms:.0f} tok/s peak={peak:.1f}GiB", flush=True)
