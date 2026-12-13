"""Shared helpers for the fast decoding checks: load models, time a decoding step, compare logits."""

import glob
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache
from transformers.models.qwen3 import modeling_qwen3

import fastdecode
import loopres  # noqa: F401  registers the "loopres" model type
from loopres.model import LoopResConfig

HUB = Path(os.path.expanduser("~/.cache/huggingface/hub"))
STOCK = modeling_qwen3.ALL_ATTENTION_FUNCTIONS

# Qwen3 shapes with random weights. Only for speed and for "do both paths agree", not for quality.
SHAPES = {
    "0.6B": dict(hidden_size=1024, intermediate_size=3072, num_hidden_layers=28, num_attention_heads=16,
                 num_key_value_heads=8, tie_word_embeddings=True, loop_layers=(7, 21)),
    "4B": dict(hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32,
               num_key_value_heads=8, tie_word_embeddings=True, loop_layers=(9, 27)),
    "8B": dict(hidden_size=4096, intermediate_size=12288, num_hidden_layers=36, num_attention_heads=32,
               num_key_value_heads=8, tie_word_embeddings=False, loop_layers=(9, 27)),
}


def snapshot():
    return glob.glob(str(HUB / "models--oahzxl--LoopRes-Qwen3-1.7B/snapshots/*"))[0]


def load_released(dtype=torch.bfloat16):
    return AutoModelForCausalLM.from_pretrained(snapshot(), dtype=dtype, attn_implementation="sdpa").cuda().eval()


def build_random(name, dtype=torch.bfloat16):
    config = LoopResConfig(
        head_dim=128, vocab_size=151936, max_position_embeddings=32768, rope_theta=1000000, rms_norm_eps=1e-6,
        **SHAPES[name],
    )
    torch.manual_seed(0)
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, attn_implementation="sdpa")
    return model.eval()


def use(kind):
    modeling_qwen3.ALL_ATTENTION_FUNCTIONS = STOCK if kind == "stock" else fastdecode.Shim()


def step_time(model, history, batch, kind):
    """Milliseconds per decoded step at this history length, and peak memory. (None, None) if it runs out of memory."""
    use(kind)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    marks = []

    def mark(index, done):
        torch.cuda.synchronize()
        marks.append((index, time.perf_counter()))

    try:
        ids = torch.randint(1000, 100000, (batch, history), device="cuda")
        cache = DynamicCache() if kind == "stock" else fastdecode.new_cache(model, history + 200)
        fastdecode.generate(model, ids, torch.ones_like(ids), 129, cache,
                            forced=torch.full((batch, 129), 1000, device="cuda"), report=mark)
        (i0, t0), (i1, t1) = marks[-2], marks[-1]
        result = 1000 * (t1 - t0) / (i1 - i0), torch.cuda.max_memory_allocated() / 2**30
    except torch.OutOfMemoryError:
        result = None, None
    cache = ids = None
    torch.cuda.empty_cache()
    return result


def logits_run(model, kind, input_ids, mask, steps, forced=None):
    """Decode `steps` tokens (or follow `forced`), return the tokens and all logits as (steps, batch, vocab)."""
    use(kind)
    cache = DynamicCache() if kind == "stock" else fastdecode.new_cache(model, input_ids.shape[1] + steps)
    tokens, logits = fastdecode.generate(model, input_ids, mask, steps, cache, forced=forced, keep_logits=True)
    del cache
    return tokens, torch.stack(logits).float().cpu()


def compare(a, b):
    """Top choice agreement, mean summed probability difference, relative logit error, number of positions."""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    prob = (a.softmax(-1) - b.softmax(-1)).abs().sum(-1).mean().item()
    rel = ((a - b).norm() / a.norm()).item()
    return agree, prob, rel, n * a.shape[1]
