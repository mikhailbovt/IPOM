# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Compare linear arithmetic seen by the dispatcher for each of the fitted widths."""

import json
import sys
from collections import Counter
from math import prod
from pathlib import Path

site, target, library = sys.argv[1:]
sys.path[:0] = [target, site, library, str(Path(__file__).parent)]
import torch
from networks import Predictor
from torch.utils._python_dispatch import TorchDispatchMode

import ipom

assert Path(ipom.__file__).parent == Path(target) / "ipom"
assert sys.flags.isolated and torch.get_num_threads() == 1
torch.use_deterministic_algorithms(True)
METHODS = ["ipom", "mono", "transformer", "moe_total", "moe_active", "ssm"]


def count(model, w):
    ridge = 8 * 36 + 8 * 6 * 2 + 6 * 2
    if model == "ipom":
        return 18 * (17 * w * w + 10 * w) + ridge + 8 * 12 + 12
    if model == "mono":
        return 17 * (14 * w * w + 7 * w) + ridge + (16 + 9 * 6) * w + 8
    if model == "ssm":
        token = 7 * w + 18 * w * w
    elif model == "transformer":
        token = 7 * w + 16 * w * w
    else:
        expert = 10 if model == "moe_total" else 18
        token = 7 * w + 2 * (4 * w * w + 4 * w + 4 * w * expert)
    return 18 * token + ridge + (2 + 9 * 6) * w + (0 if model == "ssm" else 4 * (81 + 9) * w)


def matched():
    options = []
    for width in range(24, 41):
        target = count("ipom", width)
        picked = {}
        for method in METHODS:
            stride = 1 if method in ("ipom", "mono", "ssm") else 3
            chosen = min(range(stride, 61, stride), key=lambda k: abs(count(method, k) - target))
            picked[method] = chosen
        gaps = [abs(count(k, v) / target - 1.0) for k, v in picked.items()]
        options.append((max(gaps), sum(gaps), width, picked))
    return min(options)[-1]


class CallLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.seen = Counter()
        self.calls = Counter()
        self.direction = "forward"

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name.split("::")[-1]
        self.calls[self.direction + " " + name] += 1
        if name in ("mm", "bmm", "addmm", "baddbmm", "mv", "dot"):
            off = int(name.startswith(("add", "badd")))
            a, b = args[off : off + 2]
            assert a.shape[-1] == b.shape[-2 if b.ndim > 1 else -1]
            m = prod(a.shape[:-2]) if a.ndim >= 2 else 1
            form = (
                m,
                a.shape[-2] if a.ndim >= 2 else 1,
                a.shape[-1],
                b.shape[-1] if b.ndim > 1 else 1,
            )
            self.seen[self.direction, name, *form] += 1
        elif "scaled_dot_product" in name:
            ix = int(name.endswith("backward"))
            assert name in (
                "_scaled_dot_product_flash_attention_for_cpu",
                "_scaled_dot_product_flash_attention_for_cpu_backward",
            )
            q, k, v = args[ix : ix + 3]
            head = prod(q.shape[:-2])
            assert q.shape[-1] == k.shape[-1] == v.shape[-1] and k.shape == v.shape
            # Q K^T and scores V. Attribute their four derivatives separately.
            for m, r, n in (
                (q.shape[-2], q.shape[-1], k.shape[-2]),
                (q.shape[-2], k.shape[-2], v.shape[-1]),
            ):
                self.seen[self.direction, name, head, m, r, n] += 1 + ix
        return func(*args, **(kwargs or {}))

    def report(self):
        return [
            dict(stage=k[0], op=k[1], shape=list(k[2:]), repeat=v) for k, v in self.seen.items()
        ]


def run(regime, name, widths, seed):
    c = dict(methods=METHODS, widths=widths, l2=0.01, eta=0.85)
    net = Predictor(ipom, name, seed, c)
    g = torch.Generator().manual_seed(seed + 888)

    def random(n, f):
        return torch.rand(16, n, f, dtype=torch.double, generator=g) * 1.6 - 0.8

    x, y, q, result = random(8, 3), random(8, 2), random(1, 3), random(1, 2)

    def step(counter=None):
        own, common = net.predict(x, y, q)
        loss = ((own - result).square().mean() + (common - result).square().mean()) * 0.5
        if net.skew:
            loss = loss + 0.01 * torch.stack(net.skew).mean()
        if counter:
            counter.direction = "backward"
        grads = torch.autograd.grad(loss, tuple(net.params.values()))
        return [own.detach(), common.detach(), *grads]

    ordinary = step()
    tape = CallLog()
    with tape:
        observed = step(tape)
    assert all(
        torch.isfinite(v).all() and torch.equal(v, w)
        for v, w in zip(ordinary, observed, strict=True)
    )
    params = {k: p.numel() for k, p in net.params.items()}
    activity = sum(
        v for k, v in params.items() if name.startswith("moe") and k[:3] in ("l0e", "l1e")
    )
    metric = dict(
        series=regime,
        method=name,
        seed=seed,
        width=net.w,
        params=params,
        count=sum(params.values()),
        nominal=sum(params.values()) - activity // 2,
        nonzero=sum(torch.count_nonzero(a).item() for a in observed[2:]),
        routes=net.histogram(),
        terms=tape.report(),
        calls=tape.calls,
        forward=count(name, net.w),
    )
    return metric


if __name__ == "__main__":
    rows = []
    for seed in (1425201, 1425202):
        for tag, w in (("size", [24, 20, 18, 18, 18, 18]), ("work", list(matched().values()))):
            for k in METHODS:
                rows.append(run(tag, k, w, seed))
    print(json.dumps(rows, allow_nan=False))
