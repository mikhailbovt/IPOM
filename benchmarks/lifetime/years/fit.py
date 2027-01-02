# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Recover the actual optimizer boundary and predict without the evaluation answers."""

import json
import sys
from pathlib import Path
from time import perf_counter

site, wheel, host, mode = sys.argv[1:]
sys.path[:0] = [site, wheel, host]
import numpy as np
import torch
from front import Instrument

import ipom

assert Path(ipom.__file__).parent == Path(wheel) / "ipom" and torch.get_num_threads() == 1
torch.use_deterministic_algorithms(True)


def load(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def compare(a, b):
    if isinstance(a, (tuple, list, dict)):
        assert type(a) is type(b) and len(a) == len(b)
        for j in a if isinstance(a, dict) else range(len(a)):
            compare(a[j], b[j])
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    else:
        assert a == b


def train(i, seed, items):
    model = Instrument(seed)
    optim = torch.optim.Adam(model.parameters(), lr=0.003, foreach=False)
    if mode != "init":
        saved = load(f"{i}.pt")
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optimizer"])

    def snapshot():
        return dict(model=model.state_dict(), optimizer=optim.state_dict())

    def step(j, n):
        optim.param_groups[0]["lr"] = 0.003 if n < 720 else 0.0006
        optim.zero_grad(set_to_none=True)
        outputs = model.describe(items["words"][j]).value
        err = sum(
            torch.nn.functional.cross_entropy(u, t)
            for u, t in zip(outputs.split([8, 8, 8, 4], 1), items["labels"][j].T, strict=True)
        )
        actual = model.move(items["motor"][j]).value
        cost = (actual - items["y"][j]).square().mean()
        (err + 6 * cost).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optim.step()
        return [float(err.detach()), float(cost.detach())]

    def boundary():
        return dict(**snapshot(), grad=[p.grad for p in model.parameters()])

    losses = []
    count = 0 if mode == "init" else 450
    offset = 450 if mode == "finish" else 0
    for j in range(count):
        losses.append(step(j, j + offset))
        if j == 0:
            compare(load(f"check{i}.pt"), boundary())
    torch.save(snapshot(), f"next{i}.pt")
    if mode != "finish":
        step(count, count)
        torch.save(boundary(), f"nextcheck{i}.pt")
    else:
        np.savez(f"kernel{i}.npz", **{k: v.cpu().numpy() for k, v in model.state_dict().items()})
    np.save(f"curve{i}.npy", np.asarray(losses), allow_pickle=False)


@torch.no_grad()
def evaluate(i, items):
    model = Instrument.restore(f"kernel{i}.npz")
    captured = {}
    for treatment in ("", "observation", "request"):
        call = model.describe(items["words"], treatment)
        effect = model.move(items["motor"], treatment)
        captured[treatment + "labels"] = model.decode(call.value).numpy()
        for src, obj in (("cue", call), ("motor", effect)):
            for k, x in obj._asdict().items():
                captured[treatment + src + k] = x.numpy()
    np.savez(f"observed{i}.npz", **captured)


def main():
    for i, seed in enumerate(json.loads(Path("seeds.json").read_bytes())):
        with np.load(f"{i}.npz", allow_pickle=False) as f:
            payload = {k: torch.from_numpy(v) for k, v in f.items()}
        start = perf_counter()
        if mode == "practice":
            assert set(payload) == {"words", "motor"}
            evaluate(i, payload)
        else:
            train(i, seed, payload)
        print(i, mode, perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
