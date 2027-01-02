"""Synthetic test equipment. Keep these laws outside inference and acquisition code."""

import math

import torch

D = torch.float64


def random_stream(seed):
    return torch.Generator().manual_seed(seed)


def measure(coefficients, points):
    """Two values coupled to a command, with one law per independent batch lane."""
    x, y, u = points.unbind(-1)
    a = math.pi * coefficients[:, 0, None]
    rotated = torch.stack((a.cos() * x - a.sin() * y, a.sin() * x + a.cos() * y), -1)
    return (
        rotated * (0.38 + 0.06 * coefficients[:, None, 1:2])
        + coefficients[:, None, 2:4] * u[..., None] * 0.24
        + coefficients[:, None, 4:6] * 0.12
        + coefficients[:, None, 6:8] * torch.stack((y * u, x * u), -1) * 0.085
    )


def samples(seed, count):
    rng = random_stream(seed)

    def uniform(*shape):
        return torch.rand(shape, dtype=D, generator=rng) * 2 - 1

    law = uniform(count, 8)
    grid = torch.cartesian_prod(*[torch.tensor([-0.62, 0.62], dtype=D)] * 3)
    corners = grid[uniform(count, 8).argsort(dim=1)] + 0.13 * uniform(count, 8, 3)
    free = 0.82 * uniform(count, 8, 3)
    support = torch.where(uniform(count, 1, 1) < 0, corners, free)
    test = 0.85 * uniform(count, 1, 3)
    return support, measure(law, support), test, measure(law, test)


def lessons(seed, steps, batch):
    data = samples(seed, steps * batch)
    return zip(*(part.split(batch) for part in data), strict=True)


def material(seed, n, order, phase=0):
    """Produce two terminal outcomes for a hidden three-step sequence."""
    inputs = torch.rand((2, n, 5), generator=random_stream(seed + 100 * phase + 7), dtype=D)
    inputs = inputs * 1.5 - 0.75
    law = [
        torch.rand(n, 8, generator=random_stream(seed + j), dtype=D) * 2 - 1 for j in (2 * phase, 1)
    ]
    values = []
    for batch in inputs:
        x = batch[:, :2]
        for i, index in enumerate(order):
            point = torch.cat((x, batch[:, i + 2 : i + 3]), dim=1)
            x = measure(law[index], point[:, None])[:, 0]
        values.append(x)
    return inputs, values


def order_request(seed, n):
    rng = random_stream(seed)

    def sample(*shape):
        return torch.rand(shape, dtype=D, generator=rng) * 2 - 1

    return 0.7 * sample(n, 2), 0.25 * sample(n, 2), 0.75 * sample(6, n, 3)


def probes(seed, n, phase):
    """Four fresh checks per station, separate from pupils' learning examples."""
    points, labels = {}, {}
    rng = random_stream(seed + 542 + phase)
    for name, shift in (("north", 2 * phase), ("south", 1)):
        coeff = torch.rand(n, 8, generator=random_stream(seed + shift), dtype=D) * 2 - 1
        x = (torch.rand(n, 4, 3, generator=rng, dtype=D) * 2 - 1) * 0.73
        points[name] = x
        labels[name] = measure(coeff, x)
    return points, labels
