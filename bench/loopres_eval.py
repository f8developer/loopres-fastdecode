"""Run the LoopRes authors' trained 1.7B model on MATH-500 and score it their way.

Same prompt, sampling and grader as their configs/eval.yaml. Differences: replies are cut at 8192 tokens
(theirs: 32768), problems are a random sample, and generation uses transformers instead of their server.
Results are appended per batch, so a stopped run keeps what it finished.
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

import loopres  # noqa: F401  registers the "loopres" model type

ROOT = Path(__file__).resolve().parent.parent
HUB = Path(os.path.expanduser("~/.cache/huggingface/hub"))
MINUTES = float(os.environ.get("MINUTES", 60))
MAX_NEW = int(os.environ.get("MAX_NEW", 8192))
BATCH = int(os.environ.get("BATCH", 6))
OUT = ROOT / "bench/logs/loopres_math500.jsonl"

torch.cuda.set_per_process_memory_fraction(0.88)  # the desktop uses this card too
torch.manual_seed(0)

spec = importlib.util.spec_from_file_location("math_grader", ROOT / "third_party/LoopRes/scripts/tasks/utils.py")
grader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grader)

snapshot = glob.glob(str(HUB / "models--oahzxl--LoopRes-Qwen3-1.7B/snapshots/*"))[0]
problems = [json.loads(line) for line in open(glob.glob(str(HUB / "datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl"))[0])]
random.Random(0).shuffle(problems)  # any prefix of the list is a fair sample

tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
model, info = AutoModelForCausalLM.from_pretrained(
    snapshot, dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True
)
bad = {key: list(value)[:5] for key, value in info.items() if value}
print("LOAD problems:", bad or "none", flush=True)
if info.get("missing_keys") or info.get("mismatched_keys"):
    raise SystemExit("weights did not load completely; results would be meaningless")
model = model.cuda().eval()


def generate(questions, max_new):
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        for q in questions
    ]
    batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(
            **batch, max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
            pad_token_id=151643, eos_token_id=[151645, 151643],
        )
    new = out[:, batch["input_ids"].shape[1]:]
    lengths = [int((row != 151643).sum()) for row in new]
    finished = [bool((row == 151645).any()) for row in new]
    return tokenizer.batch_decode(new, skip_special_tokens=True), lengths, finished


reply, _, _ = generate(["What is 12 * 13? Please put your final answer within \\boxed{}."], 600)
print("SMOKE reply ends:", repr(reply[0][-200:]), flush=True)

OUT.parent.mkdir(exist_ok=True)
done = [json.loads(line) for line in open(OUT)] if OUT.exists() else []
seen = {row["id"] for row in done}
todo = [p for p in problems if p["unique_id"] not in seen]
start, batch_size = time.time(), BATCH
while todo and time.time() - start < MINUTES * 60:
    chunk = todo[:batch_size]
    questions = [p["problem"].strip() + "\n\nPlease reason step by step, and put your final answer within \\boxed{}." for p in chunk]
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    try:
        replies, lengths, finished = generate(questions, MAX_NEW)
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
    print(
        f"PROGRESS n={len(done)} accuracy={100 * sum(r['correct'] for r in done) / len(done):.1f}% "
        f"cut_off={sum(not r['finished'] for r in done)} mean_tokens={sum(r['tokens'] for r in done) / len(done):.0f} "
        f"batch_speed={sum(lengths) / seconds:.0f}tok/s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB",
        flush=True,
    )
    torch.cuda.empty_cache()
print("EVAL FINISHED", flush=True)
