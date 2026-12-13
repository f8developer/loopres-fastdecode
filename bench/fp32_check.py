"""Where does the small mismatch between the stock and fast paths come from?

Same prompts, same forced tokens, four runs: stock and fast in bf16, stock and fast in float32.
If rounding is the reason, the float32 pair should agree almost exactly, and the bf16 pair should be about
as far apart as bf16 is from float32 on its own.
"""

import torch
from transformers import AutoTokenizer

import fdbench

tokenizer = AutoTokenizer.from_pretrained(fdbench.snapshot(), padding_side="left")
texts = [tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
         for q in ["What is 12 * 13?", "A car travels 150 km in 2.5 hours. What is its average speed in metres per second? Explain."]]
batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
ids, mask = batch.input_ids, batch.attention_mask

torch.manual_seed(0)
model = fdbench.load_released(torch.bfloat16)
tokens, bf_stock = fdbench.logits_run(model, "stock", ids, mask, 200)
steps = tokens.shape[1]
_, bf_fast = fdbench.logits_run(model, "fast", ids, mask, steps, forced=tokens)
del model
torch.cuda.empty_cache()

model = fdbench.load_released(torch.float32)
_, f_stock = fdbench.logits_run(model, "stock", ids, mask, steps, forced=tokens)
_, f_fast = fdbench.logits_run(model, "fast", ids, mask, steps, forced=tokens)

for label, a, b in (
    ("bf16 stock vs bf16 fast", bf_stock, bf_fast),
    ("fp32 stock vs fp32 fast", f_stock, f_fast),
    ("bf16 stock vs fp32 stock", bf_stock, f_stock),
    ("bf16 fast vs fp32 stock", bf_fast, f_stock),
):
    agree, prob, rel, n = fdbench.compare(a, b)
    print(f"FP32 {label}: top_choice_agreement={agree:.4f} probability_difference={prob:.5f} relative_logit_error={rel:.1e} positions={n}", flush=True)
