"""Faster one-token-at-a-time generation for the LoopRes model, with the same math.

The stock path copies the whole KV cache several times per token (growing it by concatenation, then duplicating
key/value heads). Here the cache is allocated once, and decoding reads it without copies.
"""

import torch
from transformers import DynamicCache, LogitsProcessorList
from transformers.cache_utils import DynamicLayer
from transformers.generation import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
from transformers.models.qwen3 import modeling_qwen3

EOS = (151645, 151643)
PAD = 151643
stock_attention = modeling_qwen3.ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)


def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if query.shape[2] != 1:  # reading the prompt: unchanged
        return stock_attention(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
    batch, heads, _, dim = query.shape
    groups = key.shape[1]
    q = query.reshape(batch, groups, heads // groups, dim)  # query heads that share one key head
    scores = torch.matmul(q, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        mask = attention_mask[..., : scores.shape[-1]]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min) if mask.dtype == torch.bool else scores + mask
    weights = scores.float().softmax(-1).to(q.dtype)
    return torch.matmul(weights, value).reshape(batch, 1, heads, dim), None


class Shim:
    def get_interface(self, name, default):
        return attention


class PreallocatedLayer(DynamicLayer):
    def __init__(self, capacity):
        super().__init__()
        self.capacity, self.length = capacity, 0

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            batch, heads, _, dim = key_states.shape
            self.key_store = key_states.new_empty(batch, heads, self.capacity, dim)
            self.value_store = value_states.new_empty(batch, heads, self.capacity, dim)
        end = self.length + key_states.shape[-2]
        if end > self.capacity:
            raise RuntimeError("KV cache capacity exceeded")
        self.key_store[:, :, self.length:end] = key_states
        self.value_store[:, :, self.length:end] = value_states
        self.length = end
        self.keys, self.values = self.key_store[:, :, :end], self.value_store[:, :, :end]
        return self.keys, self.values


def install():
    modeling_qwen3.ALL_ATTENTION_FUNCTIONS = Shim()


def new_cache(model, capacity):
    config = model.config
    first, last = config.loop_layers
    passes = config.num_hidden_layers + (config.steps - 1) * (last - first)  # one cache layer per pass
    cache = DynamicCache()
    cache.layers = [PreallocatedLayer(capacity) for _ in range(passes)]
    return cache


@torch.inference_mode()
def generate(model, input_ids, attention_mask, max_new, cache, forced=None, keep_logits=False, report=None):
    """Sample like `model.generate` (temperature 0.6, top-k 20, top-p 0.95). `forced` fixes the tokens (for checks)."""
    warpers = LogitsProcessorList([TemperatureLogitsWarper(0.6), TopKLogitsWarper(20), TopPLogitsWarper(0.95)])
    batch, prompt_length = input_ids.shape
    done = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
    tokens, logits_seen = [], []
    step_ids, mask = input_ids, attention_mask
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    cache_position = torch.arange(prompt_length, device=input_ids.device)
    for index in range(max_new):
        out = model(
            input_ids=step_ids, attention_mask=mask, position_ids=positions, past_key_values=cache,
            use_cache=True, cache_position=cache_position, logits_to_keep=1,
        )
        logits = out.logits[:, -1].float()
        if keep_logits:
            logits_seen.append(logits)
        if forced is not None:
            next_token = forced[:, index]
        else:
            next_token = torch.multinomial(warpers(input_ids, logits).softmax(-1), 1)[:, 0]
        next_token = torch.where(done, torch.full_like(next_token, PAD), next_token)
        tokens.append(next_token)
        done |= (next_token == EOS[0]) | (next_token == EOS[1])
        if index % 64 == 0:
            if report:
                report(index, done)
            if bool(done.all()):
                break
        step_ids = next_token[:, None]
        mask = torch.cat([mask, mask.new_ones(batch, 1)], dim=-1)
        positions = positions[:, -1:] + 1
        cache_position = cache_position[-1:] + 1
    return torch.stack(tokens, dim=1), logits_seen
