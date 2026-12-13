"""Does the authors' Triton read kernel give the right numbers on this AMD card?

Compares GPU (their kernel) with CPU (their plain PyTorch path), forward and backward.
"""

import torch
from torch import nn

from loopres.kernels import loopres_read

torch.manual_seed(0)
HIDDEN, EPS = 2048, 1e-6


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(HIDDEN) + 0.5)
        self.variance_epsilon = EPS


for count, rows in ((1, 7), (4, 300), (7, 1031)):
    base = [torch.randn(1, rows, HIDDEN) for _ in range(count)]
    keys = [torch.randn(HIDDEN) for _ in range(count)]
    loop_key, content_key = torch.randn(HIDDEN) * 0.05, torch.randn(HIDDEN) * 0.05
    norm, upstream = Norm(), torch.randn(1, rows, HIDDEN)
    results = {}
    for device in ("cpu", "cuda"):
        norm.zero_grad(set_to_none=True)
        norm.to(device)
        sources = [t.to(device, torch.bfloat16).requires_grad_() for t in base]
        static = [k.to(device).clone().requires_grad_() for k in keys]
        lk, ck = loop_key.to(device).clone().requires_grad_(), content_key.to(device).clone().requires_grad_()
        out = loopres_read(list(zip(sources, static)), lk, ck, norm)
        out.backward(upstream.to(device, torch.bfloat16))
        results[device] = {
            "out": out,
            "source_grads": torch.stack([s.grad for s in sources]),
            "static_key_grads": torch.stack([k.grad for k in static]),
            "loop_key_grad": lk.grad,
            "content_key_grad": ck.grad,
        }
    line = []
    for name, cpu in results["cpu"].items():
        a, b = cpu.detach().float(), results["cuda"][name].detach().float().cpu()
        # absolute difference when the true value is zero (one source has no key gradients)
        error = (a - b).norm() / a.norm() if a.norm() > 1e-6 else (a - b).abs().max()
        line.append(f"{name}={error.item():.1e}")
    print(f"CHECK sources={count} rows={rows}:", " ".join(line))
