"""Learn a local response to a command relative to the declared resting action."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

import ipom

WIDTH = 24
FEATURES = 4
DTYPE = torch.float64
PENALTY = 0.0002
BATCH = 16
STEPS = 1200


def response(kernel, link, points):
    """Map pairs of position and effort to a learned displacement basis."""
    if points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError("expected [..., x, y, effort] with at least one lane")
    u = points[..., 2:]
    seen = torch.cat((points[..., :2], torch.ones_like(u)), -1)
    actions = torch.stack((u, torch.zeros_like(u)), dim=-2)
    pair = link.alternatives(kernel, seen, actions, scan="unbound")
    return pair.value[..., 0, :] - pair.value[..., 1, :]


class Instrument(nn.Module):
    """One shared encoder and a learned interface. An instrument owns its local map."""

    def __init__(self, seed):
        super().__init__()
        self.kernel = ipom.Kernel(WIDTH, seed=seed, dtype=DTYPE)
        self.link = ipom.CommonReason(WIDTH, 3, 1, FEATURES, seed=seed + 17, dtype=DTYPE)
        with torch.no_grad():
            for p in self.kernel.parameters():
                p.mul_(0.40)
            for p in self.link.parameters():
                p.mul_(0.65)

    def forward(self, points):
        return response(self.kernel, self.link, points)

    def plan(self, candidates, questions, count, *, state=None):
        """Compare pairs of alternatives without querying the calibration device."""
        x = self(candidates)
        pairs = self(questions)
        if pairs.ndim != 4 or pairs.size(2) != 2:
            raise ValueError("expected [lanes, goals, 2, 3] pairs")
        if state is None:
            state = prior(x)
        return state.plan_probes(x, pairs[:, :, 0] - pairs[:, :, 1], count=count)

    def loss(self, shown, readings, query, measured):
        design = self(torch.cat((shown, query), 1))
        x, z = design.split((shown.size(1), query.size(1)), dim=1)
        eye = torch.eye(FEATURES, dtype=x.dtype, device=x.device)
        # During meta-training differentiate through a fresh fit for every device.
        fit = torch.linalg.solve(x.mT @ x + PENALTY * eye, x.mT @ (readings - shown[..., :2]))
        return (query[..., :2] + z @ fit - measured).square().mean()


def prior(x):
    return ipom.OnlineRidge.empty(
        FEATURES, 2, batch=len(x), dtype=x.dtype, device=x.device, penalty=PENALTY
    )


def calibrate(model, shown, readings):
    x = model(shown)
    return prior(x).update(x, readings - shown[..., :2])


def _step(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    value = model.loss(*batch)
    if not bool(torch.isfinite(value)):
        raise ArithmeticError("non-finite calibration loss")
    value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return value.item()


def _check_continuation(model, optimizer, first, second):
    """Rehearse on copies. A restored optimizer must yield exactly the same next step."""
    a, b = deepcopy(model), deepcopy(model)
    opt = torch.optim.Adam(a.parameters(), lr=0.002, foreach=False)
    opt.load_state_dict(deepcopy(optimizer.state_dict()))
    _step(a, opt, first)
    gradients = {k: float(p.grad.norm()) for k, p in a.named_parameters()}
    for component in ("kernel", "link"):
        if not any(v > 0 for k, v in gradients.items() if k.startswith(component + ".")):
            raise ArithmeticError("disconnected gradient")
    checkpoint = ipom.encode({k: p.detach().clone() for k, p in a.state_dict().items()})
    b.load_state_dict(ipom.decode(checkpoint), strict=True)
    copy = torch.optim.Adam(b.parameters(), lr=0.002, foreach=False)
    copy.load_state_dict(deepcopy(opt.state_dict()))
    if _step(a, opt, second) != _step(b, copy, second):
        raise ArithmeticError("loss diverged on restore")
    for left, right in zip(a.parameters(), b.parameters(), strict=True):
        if not torch.equal(left, right) or not torch.equal(left.grad, right.grad):
            raise ArithmeticError("weights or gradients diverged on restore")
        for key, buffer in opt.state[left].items():
            if not torch.equal(buffer, copy.state[right][key]):
                raise ArithmeticError("optimizer state diverged on restore")
    return gradients


def train(model, lessons, steps=STEPS):
    """Use independent instruments for each step. Never carry their fitted weights over."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, foreach=False)
    lessons = iter(lessons)
    first, second = next(lessons), next(lessons)
    norms = _check_continuation(model, optimizer, first, second)
    curve = []
    for i in range(steps):
        if i == 3 * steps // 4:
            optimizer.param_groups[0]["lr"] *= 0.25
        batch = (first, second)[i] if i < 2 else next(lessons)
        curve.append(_step(model, optimizer, batch))
    model.eval().requires_grad_(False)
    return curve, norms
