"""Training, explicit snapshots and immutable downstream measurements."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch


def package(file, state):
    torch.save(state, file)
    return dict(digest=sha256(file.read_bytes()).hexdigest(), bytes=file.stat().st_size)


def view(values):
    return {k: v.detach().clone() for k, v in values.items()}


def equals(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equals(v, b[k]) for k, v in a.items())
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, list):
        return len(a) == len(b) and all(equals(x, y) for x, y in zip(a, b, strict=True))
    return a == b


class Fit:
    def __init__(self, model):
        self.model = model
        self.t = 0
        self.m = {k: torch.zeros_like(v) for k, v in model.params.items()}
        self.v = view(self.m)

    def state(self):
        return dict(model=self.model.state(), t=self.t, m=view(self.m), v=view(self.v))

    def restore(self, record):
        self.model.restore(record["model"])
        self.t = record["t"]
        for name, items in (("m", self.m), ("v", self.v)):
            data = record[name]
            assert data.keys() == items.keys()
            for k, a in data.items():
                assert (
                    a.dtype == items[k].dtype
                    and a.shape == items[k].shape
                    and torch.isfinite(a).all()
                )
                items[k].copy_(a)
        assert equals(self.state(), record)

    def step(self, batch, record=False):
        model, c = self.model, self.model.c
        self.t += 1
        rate = c["lr"] * (1 if self.t <= 3 * c["steps"] // 4 else 0.25)
        with torch.enable_grad():
            pred = model.predict(batch["x"], batch["y"], batch["q"])
            parts = torch.stack([(a - batch["answer"]).square().mean() for a in pred])
            reg = torch.stack(model.skew).mean() if model.skew else parts.new_zeros(())
            grads = dict(
                zip(
                    model.params,
                    torch.autograd.grad(
                        parts.mean() + reg * c["balance"], tuple(model.params.values())
                    ),
                    strict=True,
                )
            )
        with torch.no_grad():
            for k, p in model.params.items():
                g = grads[k]
                m = self.m[k].mul_(0.9).add_(g, alpha=0.1)
                v = self.v[k].mul_(0.999).addcmul_(g, g, value=0.001)
                denom = (v / (1 - 0.999**self.t)).sqrt().add_(1.0e-8)
                p.addcdiv_(m, denom, value=-rate / (1 - 0.9**self.t))
        counts = model.histogram()
        if not record:
            return parts.detach(), counts
        return dict(
            balance=float(reg.detach()),
            loss=parts.detach(),
            hist=counts,
            grad=view(grads),
            own=pred[0].detach(),
            common=pred[1].detach(),
            after=self.state(),
        )


def row(batch, k):
    return {n: v[k] for n, v in batch.items()}


def learn(ipom, models, c, group, kind, data, stage, ram):
    start = perf_counter()
    obj = models.Predictor(ipom, kind, c["seeds"][group], c)
    trainer = Fit(obj)
    path = Path(f"{group}-{kind}.pt")
    proofs = Path(f"proof-{group}-{kind}.pt")
    if stage == "init":
        zero = trainer.state()
        proof = trainer.step(row(data, 0), record=True)
        trainer.restore(zero)
        held = package(path, dict(state=zero, probe=proof))
        return dict(
            bundle=held,
            elapsed=perf_counter() - start,
            num=sum(t.numel() for t in obj.params.values()),
            memory=ram(),
        )
    loaded = torch.load(path, weights_only=True, map_location="cpu")
    origin = 0 if stage == "start" else c["mid"]
    stop = c["mid"] if stage == "start" else c["steps"]
    trainer.restore(loaded["state"])
    assert trainer.t == origin
    first = row(data, 0)
    # A fresh process validates the full trial update before admitting any training.
    dry = trainer.step(first, record=True)
    assert equals(dry, loaded["probe"])
    trainer.restore(loaded["state"])
    accepted = perf_counter()
    tick = accepted
    track = []
    curves = []
    observed = []
    for t in range(origin, stop):
        current = row(data, t - origin)
        if t == stop - 1:
            last = trainer.state()
        if t in (origin, stop - 1):
            proof = trainer.step(current, record=True)
            if t == origin:
                assert equals(proof, dry)
            observed.append(proof)
            parts, hist = proof["loss"], proof["hist"]
        else:
            parts, hist = trainer.step(current)
        track.append(parts)
        if t == origin:
            routing = torch.tensor(hist, dtype=torch.int64)
        else:
            routing += torch.tensor(hist, dtype=torch.int64)
        if (t + 1) % c["interval"] == 0 or t == stop - 1:
            means = torch.stack(track).mean(0)
            assert torch.isfinite(means).all()
            end = perf_counter()
            curves.append(
                dict(
                    until=t + 1,
                    count=len(track),
                    seconds=end - tick,
                    own=float(means[0]),
                    common=float(means[1]),
                )
            )
            track = []
            tick = end
    state = trainer.state()
    scratch = package(proofs, dict(first=observed[0], last=observed[-1], before=last))
    if stage == "start":
        probe = trainer.step(row(data, stop - origin), record=True)
        trainer.restore(state)
        output = package(Path("next-" + str(path)), dict(state=state, probe=probe))
    else:
        output = package(Path("next-" + str(path)), state["model"])
        package(Path("optimizer-" + str(path)), dict(m=state["m"], v=state["v"], t=state["t"]))
    return dict(
        bundle=output,
        proof=scratch,
        exact=True,
        origin=origin,
        stop=stop,
        curves=curves,
        usage=routing.tolist(),
        admitted=accepted - start,
        elapsed=perf_counter() - start,
        memory=ram(),
    )


def baseline(x, y, q, c):
    def mapping(x):
        return torch.cat([x, torch.ones_like(x[..., :1]), x[..., :2] * x[..., 2:]], dim=2)

    features = mapping(x)
    near = ((x - q) ** 2).sum(-1).argmin(1)
    values = torch.gather(y, 1, near[:, None, None].expand(-1, -1, 2))
    full = torch.linalg.solve(
        features.mT @ features + c["l2"] * torch.eye(6, dtype=x.dtype), features.mT @ y
    )
    return dict(
        analytic=mapping(q) @ full,
        near=values,
        mean=y.mean(1, keepdim=True),
        empty=torch.zeros_like(q[..., :2]),
    )


@torch.no_grad()
def forecast(ipom, models, c, group, kind, data, ram):
    begin = perf_counter()
    obj = models.Predictor(ipom, kind, c["seeds"][group], c)
    raw = torch.load(Path(f"{group}-{kind}.pt"), weights_only=True, map_location="cpu")
    x, y, q = data["x"], data["y"], data["q"]
    reset = obj.predict(x, y, q)
    assert all(torch.equal(a, b) for a, b in zip(reset, obj.predict(x, y, q), strict=True))
    obj.restore(raw)
    tick = perf_counter()
    treatment = obj.predict(x, y, q)
    counts = obj.histogram()
    prices = []
    trials = [obj.own, obj.common]
    for i in range(8):
        both = {}
        for n in [0, 1] if (i + group) % 2 == 0 else [1, 0]:
            obj.routes = []
            start = perf_counter()
            result = trials[n](x, y, q)
            both[n] = perf_counter() - start
            assert torch.equal(result, treatment[n])
        prices.append([both[0], both[1]])
    n = c["control"]
    alt = obj.predict(x, torch.cat((y[:n].roll(1, 0), y[n:].roll(1, 1))), q)
    assert equals(obj.state(), raw)
    measured = dict(
        own=treatment[0],
        common=treatment[1],
        random_own=reset[0],
        random_common=reset[1],
        wrong_own=alt[0],
        wrong_common=alt[1],
    )
    if kind == "mono":
        measured["inverted"] = obj.own(x, y, -q)
    if kind == "ipom":
        for mode in ("state", "command", "memory"):
            measured[mode] = obj.own(x, y, q, mode)
    assert all(torch.isfinite(value).all() for value in measured.values())
    packet = package(Path(f"answer-{group}-{kind}.pt"), measured)
    return dict(
        bundle=packet,
        prices=prices,
        counts=counts,
        setup=tick - begin,
        elapsed=perf_counter() - begin,
        memory=ram(),
    )


def run(ipom, models, d, stage, ram):
    c = d["config"]
    reports = []
    for group, points in enumerate(d["inputs"]):
        if stage == "predict":
            package(Path(f"base-{group}.pt"), baseline(**points, c=c))
        for position in range(len(c["methods"])):
            kind = c["methods"][(position + group) % len(c["methods"])]
            if stage == "predict":
                record = forecast(ipom, models, c, group, kind, points, ram)
            else:
                record = learn(ipom, models, c, group, kind, points, stage, ram)
            reports.append(dict(group=group, kind=kind, **record))
    return dict(items=reports)
