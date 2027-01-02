# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Replay controlled internal changes under the installed kernel, before reading costs."""

import sys
import time
from pathlib import Path

site, dist, history, root = sys.argv[1:]
sys.path[:0] = [dist, site, history]
import numpy as np
import torch
from front import Instrument

import ipom

assert Path(ipom.__file__).parent == Path(dist) / "ipom" and torch.get_num_threads() == 1
assert {"factory", "numeric", "plant", "judge"}.isdisjoint(sys.modules)
torch.use_deterministic_algorithms(True)
MODES = ("real", "cut", "common", "reason", "request", "stale", "reverse", "nearest", "frozen")
SCENES = ["firstCycle", "secondCycle", "interrupt", "novel", "later"]


def vector(model, inputs, mode):
    x, u = inputs.chunk(2, dim=1)
    actual = model.drive(model.core, x, u)
    if mode in ("real", "stale", "reverse"):
        return actual.value
    w = model.drive.weights

    def apply(key, z):
        return z @ w[key] + w[key + "_b"]

    if mode == "reason":
        donor = model.drive(model.core, x, -u)
        return apply("features", donor.reason)
    observed = -x if mode == "common" else x
    first, h = model.core(apply("observe", observed)[:, None])
    context = first[:, 0]
    if mode != "common":
        assert torch.equal(context, actual.common)
    # The cut suppresses the context-dependent summand. Preserve the learned bias and H.
    message = apply("request", torch.zeros_like(u) if mode == "request" else u)
    message = message + apply("common", torch.zeros_like(context) if mode == "cut" else context)
    response, _ = model.core(message[:, None], state=h)
    joint = torch.cat([response[:, 0], context], 1)
    return apply("features", apply("reason", joint).tanh())


def read(home, k):
    with np.load(home / (k + ".npz"), allow_pickle=False) as data:
        return {n: torch.from_numpy(v) for n, v in data.items()}


def exercise(name):
    base = Path(root)
    front = base / "train" / name
    post = base / "cold" / name
    model = Instrument.restore(post / "model.npz")
    prefix = read(front, "openOut")
    first = read(front, "linkIn")
    second = read(front, "updateIn")
    old = read(front, "runOut")
    refresh = read(front, "resumeOut")
    cold = read(post, "coldOut")
    last = read(post, "lastOut")
    offers = [
        read(home, label + "In")[scene + "Menu"]
        for home, label, scene in [
            (front, "run", "sceneA"),
            (front, "resume", "sceneA"),
            (front, "resume", "sceneB"),
            (post, "cold", "sceneC"),
            (post, "last", "sceneD"),
        ]
    ]

    def fitted(rows, points, key):
        X = rows[key + "Input"]
        y = points[key + "Outcome"] - X[:, :2]
        features = vector(model, X, "real")
        prior = ipom.OnlineRidge.empty(6, 2, penalty=0.001)
        return prior.update(features[None], y[None]).weights()[0], X, y

    bank = [fitted(prefix, first, key) for key in ("axis", "rotor")]
    newer = bank.copy()
    newer[int(second["changed"])] = fitted(read(front, "detectOut"), second, "repair")
    out = {}
    for j, (tag, record, options) in enumerate(
        zip(SCENES, [old, refresh, refresh, cold, last], offers, strict=True)
    ):
        support = bank if not j else newer
        seq = refresh["renewSequence"] if j else old["induceSequence"]
        init = record[tag + "Origin"]
        goal = record[tag + "Goal"]
        for mode in MODES:
            sources = bank if mode == "stale" else support
            value = init.expand(4, -1)
            chain = []
            for k, u in zip(
                seq.flip(0) if mode == "reverse" else seq, options.chunk(2, dim=1), strict=True
            ):
                x = torch.cat([value, u], 1)
                coeff, pts, diff = sources[int(k)]
                if mode == "nearest":
                    value = value + diff[(x[:, None] - pts).square().sum(-1).argmin(1)]
                elif mode != "frozen":
                    value = value + vector(model, x, mode) @ coeff
                chain.append(value)
            state = torch.stack(chain, dim=1)
            scores = (state[:, 1] - goal).square().mean(-1)
            idx = int(scores.argmin())
            if mode == "real":
                torch.testing.assert_close(
                    record[tag + "Candidates"], state, atol=1.0e-10, rtol=1.0e-10
                )
                assert int(record[tag + "Choice"]) == idx
            out[tag + mode] = state.numpy()
            out[tag + mode + "Index"] = idx
    with Path(name + ".npz").open("xb") as file:
        np.savez(file, **out)


if __name__ == "__main__":
    t = time.monotonic()
    with torch.no_grad():
        for name in sorted(q.name for q in (Path(root) / "train").iterdir()):
            exercise(name)
    print(round(time.monotonic() - t, 6))
