"""Does the fast path give the same outputs as the stock path, and how much faster is it?"""

import glob
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3 import modeling_qwen3

import fastdecode
import loopres  # noqa: F401

torch.cuda.set_per_process_memory_fraction(0.88)
ROOT = Path(__file__).resolve().parent.parent
snapshot = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--oahzxl--LoopRes-Qwen3-1.7B/snapshots/*"))[0]
tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
stock = modeling_qwen3.ALL_ATTENTION_FUNCTIONS

# 1. same outputs: a padded batch of two prompts of different length, both paths fed the same tokens
texts = [tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
         for q in ["What is 12 * 13?", "A car travels 150 km in 2.5 hours. What is its average speed in metres per second? Explain."]]
batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
STEPS = 200
torch.manual_seed(0)
tokens, stock_logits = fastdecode.generate(model, batch.input_ids, batch.attention_mask, STEPS, DynamicCache(), keep_logits=True)
fastdecode.install()
_, fast_logits = fastdecode.generate(model, batch.input_ids, batch.attention_mask, STEPS, fastdecode.new_cache(model, batch.input_ids.shape[1] + STEPS), forced=tokens, keep_logits=True)
a, b = torch.stack(stock_logits[: len(fast_logits)]), torch.stack(fast_logits[: len(stock_logits)])
print(f"SAME top_choice_agreement={(a.argmax(-1) == b.argmax(-1)).float().mean().item():.4f} "
      f"probability_difference={(a.softmax(-1) - b.softmax(-1)).abs().sum(-1).mean().item():.5f} steps={len(a)}")
print("SAME sample:", repr(tokenizer.decode(tokens[0][:60], skip_special_tokens=True)))
del stock_logits, fast_logits, a, b

# 2. speed per step at a few history lengths (two sequences at once, 64 steps timed)
for history in (1000, 4000, 12000):
    for name in ("stock", "fast"):
        modeling_qwen3.ALL_ATTENTION_FUNCTIONS = stock if name == "stock" else fastdecode.Shim()
        torch.cuda.empty_cache()
        ids = torch.randint(1000, 100000, (2, history), device="cuda")
        cache = DynamicCache() if name == "stock" else fastdecode.new_cache(model, history + 200)
        marks = []

        def mark(index, done):
            torch.cuda.synchronize()
            marks.append((index, time.perf_counter()))

        torch.cuda.reset_peak_memory_stats()
        fastdecode.generate(model, ids, torch.ones_like(ids), 65 + 64, cache, forced=torch.full((2, 129), 1000, device="cuda"), report=mark)
        (i0, t0), (i1, t1) = marks[-2], marks[-1]
        print(f"SPEED {name}: {1000 * (t1 - t0) / (i1 - i0):.1f} ms per step at {history} history, peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        del cache
