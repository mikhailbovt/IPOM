"""The installed IPOM front end, shared between event addresses and motor responses."""

from pathlib import Path

import numpy as np
import torch

from ipom import CommonReason, Kernel

DT = torch.float64


class Instrument(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.core = Kernel(64, seed=seed, dtype=DT)
        self.reader = CommonReason(64, 32, 24, 28, seed=seed + 1, dtype=DT)
        self.drive = CommonReason(64, 2, 2, 6, seed=seed + 2, dtype=DT)

    def describe(self, ids, off=""):
        one = torch.nn.functional.one_hot(ids.long(), 16).to(DT)
        a, b, c, d = one.unbind(1)
        x = torch.cat([a, b], 1)
        u = torch.cat([c, d[:, :8]], 1)
        return self.reader(
            self.core, x * 0 if off == "observation" else x, u * 0 if off == "request" else u
        )

    def move(self, x, off=""):
        a, b = x.chunk(2, dim=-1)
        return self.drive(
            self.core, a * 0 if off == "observation" else a, b * 0 if off == "request" else b
        )

    @staticmethod
    def decode(v):
        return torch.stack([x.argmax(1) for x in v.split([8, 8, 8, 4], 1)], 1)

    @classmethod
    def restore(cls, path):
        bank = cls(1)
        with np.load(Path(path), allow_pickle=False) as archive:
            w = {k: torch.from_numpy(v) for k, v in archive.items()}
        bank.load_state_dict(w, strict=True)
        return bank.eval().requires_grad_(False)
