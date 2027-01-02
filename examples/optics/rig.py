"""Standalone simulator and measurements. The station must not import this module."""

from __future__ import annotations

import math
from itertools import product

import torch

D = torch.float64


def apply(rows, theta):
    """The synthetic law. One device per lane. Shape [lane, sample, feature]."""
    x, y, u = rows.unbind(-1)
    return rows[..., :2] + torch.stack((u, u * x, u * y, u * u), dim=-1) @ theta


def training(seed, steps, batch):
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        theta = 2 * torch.rand(batch, 4, 2, generator=rng, dtype=D) - 1
        theta *= torch.tensor([0.22, 0.14, 0.14, 0.12], dtype=D)[None, :, None]
        trial = 2 * torch.rand(batch, 12, 3, generator=rng, dtype=D) - 1
        output = apply(trial, theta)
        yield trial[:, :8], output[:, :8], trial[:, 8:], output[:, 8:]


def capture(centre):
    """A sensor emits one visible spot, deposited on the four neighbouring pixels."""
    location = centre * 5.0 + 11.0
    corner = location.floor().long()
    frame = centre.new_zeros(len(centre), 23, 23)
    if not ((location >= 0) & (location < 22)).all():
        raise ValueError("sensor overflow")
    for i, j in product(range(2), repeat=2):
        x, y = corner[:, 0] + i, corner[:, 1] + j
        frame[torch.arange(len(frame)), y, x] = (1.0 - (location[:, 0] - x).abs()) * (
            1.0 - (location[:, 1] - y).abs()
        )
    return frame.flatten(1)


def parse(program):
    """A tiny closed instruction set. There is no eval, shell or network access."""
    if type(program) is not list or len(program) != 4 or program[-1] != "FIRE":
        raise ValueError("expected three registers and a final trigger")
    registers = {}
    for command in program[:-1]:
        op, dest, value = command.split()
        if op != "LOAD" or dest not in ("0", "1", "2") or dest in registers:
            raise ValueError("bad register instruction")
        number = float(value)
        if not math.isfinite(number) or abs(number) > 5:
            raise ValueError("voltage outside the permitted range")
        registers[dest] = number
    return [registers[str(j)] for j in range(3)]


class Rig:
    """One physical fixture with multiple independent beams and a programmable controller."""

    def __init__(self, batch=16, seed=1420201, *, pattern=("red", "blue", "red")):
        self.batch = batch
        self.rng = torch.Generator().manual_seed(seed)
        self.order = pattern
        self.theta = {name: self.law() for name in ("red", "blue", "green")}
        self.zero = self.sample(2) * 0.125
        self.wiring = torch.eye(3, dtype=D)[torch.randperm(3, generator=self.rng)]
        self.wiring *= torch.tensor([1.4, -0.75, 1.13], dtype=D)
        self.pedestal = self.sample(3)[0] * 0.25

    def sample(self, *shape):
        return 2 * torch.rand(self.batch, *shape, dtype=D, generator=self.rng) - 1

    def law(self):
        return self.sample(4, 2) * torch.tensor([0.22, 0.14, 0.14, 0.12], dtype=D)[None, :, None]

    def menu(self, names):
        out = {}
        for name in names:
            if name == "code":
                out[name] = self.sample(1, 3)
            elif name == "sensor":
                out[name] = torch.arange(self.batch, dtype=D).reshape(-1, 1, 1)
            else:
                out[name + "Pool"] = self.sample(24, 3)
                corner = 0.63 * self.sample(8, 1, 2)
                controls = 0.88 * self.sample(8, 2, 1)
                out[name + "Practice"] = torch.cat((corner.expand(-1, -1, 2, -1), controls), -1)
        return out

    def readings(self, observations):
        readings = {}
        for name, request in observations.items():
            points = request["points"]
            if name == "code":
                readings[name] = points @ self.wiring + self.pedestal
            elif name == "sensor":
                readings[name] = self.zero[points[..., 0].long()]
            else:
                readings[name] = apply(points, self.theta[name])
        return readings

    def terminal(self, examples):
        p = examples[..., :2]
        for j, name in enumerate(self.order):
            sample = torch.cat((p, examples[..., [j + 2]]), dim=-1)
            p = apply(sample, self.theta[name])
        return p

    def exposure(self):
        centre = 0.36 * self.sample(2)
        mark = 0.28 * self.sample(2)
        identity = torch.randperm(self.batch, generator=self.rng)
        aperture = capture(centre + self.zero[identity])
        sky = torch.round(self.sample(23, 23) * 8.0) / 16.0 + 0.5
        sky[:, 4:10, 6:12] = -1.0  # unknown section of the backdrop
        sky[:, 16, 13] = 1.0
        return dict(
            sensor=identity[:, None].to(D),
            spot=aperture,
            sky=sky.flatten(1),
            mark=mark,
            nudge=0.17 * self.sample(2),
            options=0.82 * self.sample(6, 3),
        ), centre

    def execute(self, programs, centre):
        volts = torch.tensor([parse(row) for row in programs], dtype=D)
        decoded = torch.linalg.solve(self.wiring.mT, (volts - self.pedestal).mT).mT
        if not bool((decoded.abs() <= 1.0).all()):
            raise ValueError("drive exceeded its range")
        request = torch.cat((centre, decoded), 1)
        return self.terminal(request[:, None])[:, 0]
