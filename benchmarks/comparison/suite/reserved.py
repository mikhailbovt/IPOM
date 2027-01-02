"""Two unseen mechanisms. Only x, y and the authorized requests cross the role boundary."""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np
import torch

ORDERS = {"main": [0, 1], "other": [2, 1], "long": [3, 0, 2, 1]}


def episodes(config):
    assert config["closed"] is True
    n = config["pairs"]
    groups = []
    for g, seeds in enumerate(config["worlds"]):
        for seed in seeds:
            rng = np.random.default_rng(seed)

            def draw(*shape, rng=rng):
                return 2.0 * rng.random(shape) - 1.0

            p = draw(5, 12)
            points = []
            for j in range(5):
                grid = np.indices((2, 2, 2)).reshape(3, 8).T * 1.2 - 0.6
                grid = grid[rng.permutation(8)] + 0.14 * draw(8, 3)
                other = 0.81 * draw(8, 3)
                points.append(grid if (seed + j) % 2 == 0 else other)
            queries = {
                key: (0.8 * draw(n, 2), 0.85 * draw(2, n, len(chain)), 0.48 * draw(n, 2))
                for key, chain in ORDERS.items()
            }
            groups.append((g, p, np.stack(points), queries))
    sequence = np.random.default_rng(config["mix"]).permutation(len(groups))
    ids, p, inputs, q = zip(*(groups[j] for j in sequence), strict=True)
    p = np.stack(p)
    inputs = np.stack(inputs)
    g = np.asarray(ids)[:, None, None, None]
    # Dimensionless coupled states. The same amount leaves one side and enters the other.
    x0, x1, u = np.moveaxis(inputs, -1, 0)
    z = np.moveaxis(p, -1, 0)[..., None]
    flow = (0.095 + 0.035 * z[0] + 0.05 * np.tanh(1.2 * u + 0.45 * z[1])) * np.tanh(1.1 * (x0 - x1))
    opened = np.tanh(1.3 * u)
    a = (0.29 + 0.13 * z[2]) * x0 - flow + 0.18 * z[4] * opened + 0.105 * z[6]
    b = (0.29 + 0.13 * z[3]) * x1 + flow - 0.18 * z[5] * opened + 0.105 * z[7]
    transfer = np.stack((a, b), -1)
    # A second process separates sticking, motion and elastic return.
    dead = 0.18 + 0.10 * z[0]
    free = np.sign(u) * np.maximum(np.abs(u) - dead, 0)
    friction = (0.035 + 0.015 * z[1]) * np.tanh(6.0 * x1)
    spring = (0.15 + 0.08 * z[2]) * x0 + (0.12 + 0.06 * z[3]) * np.sign(x0) * np.maximum(
        np.abs(x0) - 0.37, 0
    )
    drive = (0.17 + 0.11 * z[4]) * np.where(z[5] < 0, -free, free)
    kick = 0.065 * z[6] + drive
    velocity = (0.29 + 0.12 * z[7]) * x1 - friction - spring + kick
    position = (0.32 + 0.08 * z[8]) * x0 + (0.22 + 0.10 * z[9]) * velocity + 0.085 * z[10]
    motion = np.stack((position, velocity), -1)
    values = np.where(g == 0, transfer, motion)
    assert np.isfinite(values).all() and np.abs(values).max() <= 1
    x, y = map(torch.from_numpy, (inputs, values))
    requests = {}
    for k, v in ORDERS.items():
        fields = [torch.from_numpy(np.stack([r[k][idx] for r in q])) for idx in range(3)]
        requests[k] = dict(
            value=fields[0], commands=fields[1], goal=fields[2], chain=[f"cell{i}" for i in v]
        )
    for role, ids in {
        "initial": {0: 0, 1: 1, 2: 2},
        "change": {0: 3},
        "replay": {},
        "acquire": {3: 4},
    }.items():
        support = {f"cell{k}": dict(x=x[:, a].clone(), y=y[:, a].clone()) for k, a in ids.items()}
        questions = {
            k: requests[k] for k in (("long",) if role == "acquire" else ("main", "other"))
        }
        torch.save(dict(observed=support, questions=questions), Path(role) / "data.pt")


if __name__ == "__main__":
    episodes(json.loads(Path("config.json").read_bytes()))
