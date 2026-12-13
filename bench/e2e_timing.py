"""End to end generation speed on real prompts: the stock `model.generate` against the fast path.

Real MATH-500 problems, the authors' sampling settings, two prompts at a time, up to MAX_NEW new tokens each.
Sampling is random, so the two paths don't generate the same text. Compare tokens per second, not seconds.
"""

import json
import os
import random
import time

import torch
from transformers import AutoTokenizer, DynamicCache

import fastdecode
import fdbench

torch.cuda.set_per_process_memory_fraction(0.88)
MAX_NEW = int(os.environ.get("MAX_NEW", 4096))
BATCHES = int(os.environ.get("BATCHES", 3))
tokenizer = AutoTokenizer.from_pretrained(fdbench.snapshot(), padding_side="left")
model = fdbench.load_released()
problems = [json.loads(line) for line in open(next(fdbench.HUB.glob("datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl")))]
random.Random(0).shuffle(problems)
prompts = [p["problem"].strip() + "\n\nPlease reason step by step, and put your final answer within \\boxed{}." for p in problems[: 2 * BATCHES]]


def batch_of(questions):
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
             for q in questions]
    return tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")


def run(kind, questions, max_new):
    fdbench.use(kind)
    batch = batch_of(questions)
    torch.cuda.synchronize()
    start = time.perf_counter()
    if kind == "stock":
        out = model.generate(**batch, max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                             pad_token_id=fastdecode.PAD, eos_token_id=list(fastdecode.EOS))
        new = out[:, batch.input_ids.shape[1]:]
    else:
        cache = fastdecode.new_cache(model, batch.input_ids.shape[1] + max_new)
        new, _ = fastdecode.generate(model, batch.input_ids, batch.attention_mask, max_new, cache)
        del cache
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    tokens = int((new != fastdecode.PAD).sum())
    return tokens, seconds


for kind in ("stock", "fast"):  # warm up each path once
    run(kind, prompts[:2], 64)

totals = {}
for kind in ("stock", "fast"):
    torch.manual_seed(0)
    tokens = seconds = 0
    for i in range(BATCHES):
        t, s = run(kind, prompts[2 * i: 2 * i + 2], MAX_NEW)
        tokens, seconds = tokens + t, seconds + s
        print(f"E2E {kind} batch {i + 1}: {t} tokens in {s:.0f}s = {t / s:.1f} tok/s", flush=True)
    totals[kind] = (tokens, seconds)
    print(f"E2E {kind} total: {tokens} tokens in {seconds:.0f}s = {tokens / seconds:.1f} tok/s", flush=True)
print(f"E2E fast is {(totals['fast'][0] / totals['fast'][1]) / (totals['stock'][0] / totals['stock'][1]):.2f}x the stock speed "
      f"(max_new={MAX_NEW}, {2 * BATCHES} prompts)", flush=True)
