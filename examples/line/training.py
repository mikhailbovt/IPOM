"""Learn a shared response basis from independent support and query pairs."""

import torch
from torch import nn

import ipom

PENALTY = 0.01
STEPS = 640
BATCH = 16
RATE = 0.003


class Representation(nn.Module):
    """One invocation of Common and Reason per sample, batched over worlds."""

    def __init__(self, seed):
        super().__init__()
        self.k = ipom.Kernel(24, seed=seed, dtype=torch.float64)
        self.link = ipom.CommonReason(24, 3, 1, 6, seed=seed + 71, dtype=torch.float64)
        with torch.no_grad():
            for p in self.k.parameters():
                p.mul_(0.40)
            for p in self.link.parameters():
                p.mul_(0.65)

    def forward(self, support, labels, query):
        rows = torch.cat((support, query), dim=1)
        controls = rows[..., 2:]
        seen = torch.cat((rows[..., :2], torch.ones_like(controls)), dim=2)
        design = self.link(self.k, seen, controls, scan="unbound").value
        x = design[:, : support.size(1)]
        regularizer = PENALTY * torch.eye(x.size(-1), dtype=x.dtype)
        local = torch.linalg.solve(x.mT @ x + regularizer, x.mT @ labels)
        return design[:, support.size(1) :] @ local

    def snapshot(self):
        return {name: value.clone() for name, value in self.state_dict().items()}


def train(model, episodes, *, trace=None):
    """Update the shared parameters. Discard local maps after every episode."""
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE, foreach=False)
    losses = []
    for i, (x, y, query, target) in enumerate(episodes):
        if i >= STEPS or x.shape != (BATCH, 8, 3) or y.shape != (BATCH, 8, 2):
            raise ValueError("expected a fixed batch of eight examples per world")
        if query.shape != (BATCH, 1, 3) or target.shape != (BATCH, 1, 2):
            raise ValueError("expected one fresh query per world")
        if i == 3 * STEPS // 4:
            optimizer.param_groups[0]["lr"] = RATE / 4
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x, y, query) - target).square().mean()
        if not bool(torch.isfinite(loss)):
            raise ArithmeticError("non-finite query loss")
        loss.backward()
        if trace is not None and i == 0:
            trace({key: p.grad.detach().clone() for key, p in model.named_parameters()})
        optimizer.step()
        losses.append(loss.item())
    if len(losses) != STEPS:
        raise ValueError("unexpected number of episodes")
    model.eval().requires_grad_(False)
    return losses
