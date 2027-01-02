"""Independent arithmetic for the reserved mechanisms."""

import numpy as np
import torch

ROUTES = {"main": (0, 1), "other": (2, 1), "long": (3, 0, 2, 1)}


def reference(spec):
    assert spec["closed"] is True
    pairs = spec["pairs"]
    ids = [(n, s) for n, seeds in enumerate(spec["worlds"]) for s in seeds]
    order = np.random.default_rng(spec["mix"]).permutation(len(ids))
    seq = [ids[i] for i in order]
    W = len(seq)
    groups, worlds = zip(*seq, strict=True)
    controls = {k: [] for k in ROUTES}
    inputs = []
    parameters = []
    bits = torch.tensor(
        [[1.2 * ((j >> i) & 1) - 0.6 for i in (2, 1, 0)] for j in range(8)], dtype=torch.double
    )
    for _family, seed in seq:
        rng = np.random.default_rng(seed)

        def uniform(*dims, rng=rng):
            return torch.tensor(rng.uniform(-1.0, 1.0, size=dims), dtype=torch.double)

        parameters.append(uniform(5, 12))
        banks = []
        for station in range(5):
            frame = bits[rng.permutation(8)] + 0.14 * uniform(8, 3)
            free = 0.81 * uniform(8, 3)
            banks.append(free if (station + seed) % 2 else frame)
        inputs.append(torch.stack(banks))
        for key, path in ROUTES.items():
            controls[key].append(
                (
                    0.8 * uniform(pairs, 2),
                    0.85 * uniform(2, pairs, len(path)),
                    0.48 * uniform(pairs, 2),
                )
            )
    p = torch.stack(parameters)

    def law(index, z):
        a, b, u = z.unbind(-1)
        coefs = p[:, index].T.reshape(12, W, *([1] * (z.ndim - 2)))
        family = torch.tensor(groups).reshape(W, *([1] * (z.ndim - 2)))

        def relu(q):
            return q.clamp_min(0.0)

        c = coefs
        stretch = torch.tanh((a - b) * 1.1)
        exchange = stretch * (0.095 + c[0] * 0.035 + torch.tanh(0.45 * c[1] + u * 1.2) / 20.0)
        influence = 0.18 * torch.tanh(1.3 * u)
        first = 0.105 * c[6] + (0.29 + 0.13 * c[2]) * a + influence * c[4] - exchange
        second = 0.105 * c[7] + (0.29 + 0.13 * c[3]) * b - influence * c[5] + exchange
        pair = torch.stack((first, second), dim=-1)
        compression = relu(a - 0.37) - relu(-a - 0.37)
        slack = 0.1 * c[0] + 0.18
        throttle = relu(u - slack) - relu(-u - slack)
        signed = torch.where(c[5] >= 0, 1.0, -1.0) * throttle
        term = (0.17 + 0.11 * c[4]) * signed + 0.065 * c[6]
        next_b = term + b * (0.29 + 0.12 * c[7]) - torch.tanh(6 * b) * (0.035 + 0.015 * c[1])
        next_b = next_b - (0.12 + 0.06 * c[3]) * compression - a * (0.15 + 0.08 * c[2])
        next_a = a * (0.32 + 0.08 * c[8]) + 0.085 * c[10] + next_b * (0.22 + 0.1 * c[9])
        mech = torch.stack((next_a, next_b), -1)
        y = torch.where(family[..., None] == 0, pair, mech)
        assert y.isfinite().all() and y.abs().max() <= 1
        return y

    tasks = {
        k: dict(
            zip(("value", "commands", "goal"), map(torch.stack, zip(*v, strict=True)), strict=True),
            chain=[f"cell{j}" for j in ROUTES[k]],
        )
        for k, v in controls.items()
    }
    records = [
        dict(x=matrix, y=law(i, matrix)) for i, matrix in enumerate(torch.stack(inputs).unbind(1))
    ]
    return dict(tasks=tasks, lessons=records, actual=law, groups=list(groups), seeds=list(worlds))
