"""MATH-500 for the released LoopRes-Qwen3-1.7B, with the fast decoding path and the authors' 32768 token cap.

Same prompt, sampling and grader as their configs/eval.yaml. Problems are shuffled with a fixed seed, so any
prefix of the results is a fair random sample and the run can be stopped at any time. Results are appended per
batch, and a restarted run picks up where it stopped.

Two sequences at once: LoopRes keeps 56 cache layers (it re-runs layers), so one sequence at 32768 tokens
needs about 7.5 GB of cache.
"""

import glob
import importlib.util
import json
import os
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fastdecode
import loopres  # noqa: F401  registers the "loopres" model type

ROOT = Path(__file__).resolve().parent.parent
HUB = Path(os.path.expanduser("~/.cache/huggingface/hub"))
MINUTES = float(os.environ.get("MINUTES", 60))
MAX_NEW = int(os.environ.get("MAX_NEW", 32768))
BATCH = int(os.environ.get("BATCH", 2))
OUT = ROOT / "bench/logs/loopres_math500_fast.jsonl"

torch.cuda.set_per_process_memory_fraction(0.88)  # the desktop uses this card too
torch.manual_seed(0)

spec = importlib.util.spec_from_file_location("math_grader", ROOT / "third_party/LoopRes/scripts/tasks/utils.py")
grader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grader)

snapshot = glob.glob(str(HUB / "models--oahzxl--LoopRes-Qwen3-1.7B/snapshots/*"))[0]
problems = [json.loads(line) for line in open(glob.glob(str(HUB / "datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl"))[0])]
random.Random(0).shuffle(problems)

tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
model, info = AutoModelForCausalLM.from_pretrained(
    snapshot, dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True
)
if info.get("missing_keys") or info.get("mismatched_keys"):
    raise SystemExit("weights did not load completely; results would be meaningless")
model = model.cuda().eval()
fastdecode.install()


def generate(questions):
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        for q in questions
    ]
    batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    cache = fastdecode.new_cache(model, batch.input_ids.shape[1] + MAX_NEW)
    tokens, _ = fastdecode.generate(model, batch.input_ids, batch.attention_mask, MAX_NEW, cache)
    del cache
    lengths = [int((row != fastdecode.PAD).sum()) for row in tokens]
    finished = [bool((row == fastdecode.EOS[0]).any()) for row in tokens]
    return tokenizer.batch_decode(tokens, skip_special_tokens=True), lengths, finished


OUT.parent.mkdir(exist_ok=True)
done = [json.loads(line) for line in open(OUT)] if OUT.exists() else []
seen = {row["id"] for row in done}
todo = [p for p in problems if p["unique_id"] not in seen]
start, batch_size = time.time(), BATCH
print(f"START done={len(done)} todo={len(todo)} batch={batch_size} max_new={MAX_NEW}", flush=True)
while todo and time.time() - start < MINUTES * 60:
    chunk = todo[:batch_size]
    questions = [p["problem"].strip() + "\n\nPlease reason step by step, and put your final answer within \\boxed{}." for p in chunk]
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    try:
        replies, lengths, finished = generate(questions)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if batch_size == 1:
            raise
        batch_size //= 2
        print("OOM, batch size now", batch_size, flush=True)
        continue
    seconds = time.time() - began
    todo = todo[len(chunk):]
    with open(OUT, "a") as handle:
        for problem, text, length, ended in zip(chunk, replies, lengths, finished):
            score = grader.process_results({"answer": problem["answer"]}, [[text]])["math_verify"]
            row = {"id": problem["unique_id"], "level": problem["level"], "correct": score, "tokens": length,
                   "finished": ended, "reply": text}
            done.append(row)
            handle.write(json.dumps(row) + "\n")
    n = len(done)
    p = sum(r["correct"] for r in done) / n
    print(
        f"PROGRESS n={n} accuracy={100 * p:.1f}% +-{100 * (p * (1 - p) / n) ** 0.5:.1f} "
        f"cut_off={sum(not r['finished'] for r in done)} mean_tokens={sum(r['tokens'] for r in done) / n:.0f} "
        f"batch_speed={sum(lengths) / seconds:.0f}tok/s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
        f"elapsed={(time.time() - start) / 60:.0f}min",
        flush=True,
    )
    torch.cuda.empty_cache()
print("EVAL FINISHED", flush=True)
