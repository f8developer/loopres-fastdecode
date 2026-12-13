"""Same question as fp32_check.py, for the random-weight Qwen3 shapes: is the stock/fast gap just bf16 rounding?

One network per size, built in float32, then converted to bf16 so both precisions use the same weights.
"""

import sys

import torch

import fdbench

torch.cuda.set_per_process_memory_fraction(0.88)
for name in sys.argv[1:]:
    model = fdbench.build_random(name, torch.float32)
    torch.manual_seed(1)
    ids = torch.randint(1000, 100000, (2, 200), device="cuda")
    mask = torch.ones_like(ids)
    tokens, f_stock = fdbench.logits_run(model, "stock", ids, mask, 64)
    steps = tokens.shape[1]
    _, f_fast = fdbench.logits_run(model, "fast", ids, mask, steps, forced=tokens)
    model = model.to(torch.bfloat16)
    _, b_stock = fdbench.logits_run(model, "stock", ids, mask, steps, forced=tokens)
    _, b_fast = fdbench.logits_run(model, "fast", ids, mask, steps, forced=tokens)
    for label, a, b in (
        ("fp32 stock vs fp32 fast", f_stock, f_fast),
        ("bf16 stock vs bf16 fast", b_stock, b_fast),
        ("bf16 stock vs fp32 stock", b_stock, f_stock),
    ):
        agree, prob, rel, n = fdbench.compare(a, b)
        print(f"FP32SHAPE {name} {label}: top_choice_agreement={agree:.4f} relative_logit_error={rel:.1e} positions={n}", flush=True)
    del model
    torch.cuda.empty_cache()
