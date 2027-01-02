"""Procedural lessons for a single independent training stream."""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np


def generate(seed, n, control=0):
    rng = np.random.default_rng(seed)

    def draws(*dims):
        return 2 * rng.random(dims) - 1

    slope = draws(n, 2, 2)
    command = draws(n, 2)
    origin = draws(n, 2)
    perturb = draws(n, 2)
    flat = draws(n, 2)
    constant = (np.arange(n) < control) if control else (draws(n) < -0.75)
    base = np.indices((2, 2, 2)).reshape(3, 8).T * 1.24 - 0.62
    perm = draws(n, 8).argsort(1)
    corner = draws(n, 8, 3)
    plain = draws(n, 8, 3)
    order = draws(n) < 0
    x = np.where(order[:, None, None], base[perm] + 0.13 * corner, 0.82 * plain)
    q = draws(n, 1, 3) * 0.85
    xform = 0.49 * slope / np.maximum(1.0, np.abs(slope).sum(2, keepdims=True))

    def law(z):
        value = z[:, :, :2]
        u = z[:, :, 2:3]
        y = value @ xform.swapaxes(1, 2) + 0.23 * u * command[:, None] + 0.13 * origin[:, None]
        y += 0.08 * value[:, :, ::-1] * u * perturb[:, None]
        return np.where(constant[:, None, None], 0.49 * flat[:, None], y)

    return dict(x=x, y=law(x), q=q, answer=law(q))


def main():
    spec = json.loads(Path("config.json").read_text())
    s = spec["steps"]
    b = spec["batch"]
    for i, seed in enumerate(spec["lessons"]):
        data = generate(seed, s * b)
        for stage, cut in (
            ("init", slice(0, 1)),
            ("start", slice(0, s // 2 + 1)),
            ("finish", slice(s // 2, s)),
        ):
            parts = {k: v.reshape(s, b, *v.shape[1:])[cut] for k, v in data.items()}
            np.savez(Path(stage) / f"{i}.npz", **parts)
        sample = generate(spec["questions"][i], spec["control"] + spec["trials"], spec["control"])
        del sample["answer"]
        np.savez(Path("predict") / f"{i}.npz", **sample)


if __name__ == "__main__":
    main()
