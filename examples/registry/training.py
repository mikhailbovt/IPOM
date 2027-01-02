"""Train three elementary decisions. No moving records or test maps are used."""

from copy import deepcopy
from itertools import product

import torch
from torch import nn
from torch.nn.functional import cross_entropy, one_hot

import ipom

WIDTH = 32
DTYPE = torch.float64
NAMES = ("Orchid", "Pine", "Ash")
WORDS = (*NAMES, "town", "district", "city", "zone", "location", "region")
ROLES = {"select": (9, 9), "resolve": (8, 2), "answer": (10, 2)}
STEPS = 360


def vector(code, n=5):
    return one_hot(code, n).to(DTYPE)


def report(code):
    """Zero denotes a missing report. Code 1 is the observed town with index zero."""
    return torch.cat(((code > 0).to(DTYPE).unsqueeze(-1), vector(code)[..., 2:]), dim=-1)


def question(text):
    """Tokenize by position. The model must identify both the entity and the requested field."""
    pair = text.split()
    if len(pair) != 2:
        raise ValueError("expected two words")
    return vector(torch.tensor([WORDS.index(w) for w in pair]), len(WORDS)).flatten()


def exercises():
    names, words, flipped = torch.tensor(list(product(range(3), range(6), range(2)))).T
    left = vector(torch.where(flipped.bool(), words + 3, names), 9)
    right = vector(torch.where(flipped.bool(), names, words + 3), 9)
    a, b, kind = torch.tensor(list(product(range(5), range(5), range(2)))).T
    consensus = torch.where((a == b) | (a == 0) | (b == 0), torch.maximum(a, b), 0)
    return {
        "select": (left, right, (names, words % 2)),
        "resolve": (torch.cat((report(a), report(b)), 1), vector(kind, 2), (consensus,)),
        "answer": (
            torch.cat((vector(a), vector(b)), 1),
            vector(kind, 2),
            (torch.where(kind == 0, a, b),),
        ),
    }


class Principles(nn.Module):
    """Only the kernel is shared. Each decision has its own bridges."""

    def __init__(self, seed):
        super().__init__()
        self.kernel = ipom.Kernel(WIDTH, seed=seed, dtype=DTYPE)
        self.links = nn.ModuleDict(
            {
                role: ipom.CommonReason(WIDTH, n, m, 5, seed=seed + i + 1, dtype=DTYPE)
                for i, (role, (n, m)) in enumerate(ROLES.items())
            }
        )
        with torch.no_grad():
            for p in self.parameters():
                p.mul_(0.6)

    def forward(self, role, x, y):
        return self.links[role](self.kernel, x, y, scan="unbound").value

    def loss(self, tasks):
        total = 0.0
        for role, (x, y, labels) in tasks.items():
            z = self(role, x, y)
            parts = z.split([3, 2], 1) if role == "select" else (z,)
            total = total + sum(
                cross_entropy(part, label) for part, label in zip(parts, labels, strict=True)
            )
        return total

    def restore_check(self, tasks):
        other = Principles(0)
        other.load_state_dict(deepcopy(self.state_dict()))
        for model in (self, other):
            model.zero_grad(set_to_none=True)
            model.loss(tasks).backward()
        for p, q in zip(self.parameters(), other.parameters(), strict=True):
            if p.grad is None or not p.grad.isfinite().all() or not torch.equal(p.grad, q.grad):
                raise RuntimeError("gradient mismatch on restore")
        with torch.no_grad():
            for role, (x, y, _) in tasks.items():
                if not torch.equal(self(role, x, y), other(role, x, y)):
                    raise RuntimeError("output mismatch on restore")
        self.zero_grad(set_to_none=True)


def train(model, steps=STEPS):
    tasks = exercises()
    model.restore_check(tasks)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.006)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(tasks)
        if not loss.isfinite():
            raise ArithmeticError("nonfinite loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.restore_check(tasks)
    return model.eval().requires_grad_(False)
