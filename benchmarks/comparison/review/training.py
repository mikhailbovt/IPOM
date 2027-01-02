# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Rebuild input streams, gradients, Adam boundaries and every held prediction.

Runs with only PyTorch, NumPy, the independent numerical functions and saved files.
"""

import json
import sys
from hashlib import sha256
from pathlib import Path

sys.path[:0] = sys.argv[1:3]
import independent as ref
import numpy as np
import torch

assert sys.flags.isolated and torch.get_num_threads() == 1
assert not {"train", "networks", "material", "ipom"}.intersection(sys.modules)
torch.use_deterministic_algorithms(True)
LIMIT = 1.0e-7
ERROR = 0.0


def close(actual, expected):
    global ERROR
    if type(expected) is dict:
        assert actual.keys() == expected.keys()
        for k, v in expected.items():
            close(actual[k], v)
    elif type(expected) is torch.Tensor:
        assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.double
        if expected.numel():
            d = ((actual - expected).detach().abs() / (1 + expected.detach().abs())).max().item()
            assert d <= LIMIT, ("arithmetic", d)
            ERROR = max(ERROR, d)
    elif type(expected) is float:
        assert abs(actual - expected) <= LIMIT * (1 + abs(expected))
    else:
        assert actual == expected


def exact(x, y):
    if type(y) is dict:
        assert type(x) is dict and x.keys() == y.keys()
        for k in y:
            exact(x[k], y[k])
    elif type(y) is torch.Tensor:
        assert type(x) is torch.Tensor and x.dtype == y.dtype and x.shape == y.shape
        assert x.numpy().tobytes() == y.numpy().tobytes()
    else:
        assert x == y


def stamp(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def from_disk(p):
    with np.load(p, allow_pickle=False) as items:
        return {k: torch.from_numpy(v) for k, v in items.items()}


def samples(seed, total, control):
    # Independent layout and per-component laws. No generator imports.
    rng = np.random.default_rng(seed)

    def next_block(*shape):
        return torch.from_numpy(rng.uniform(-1.0, 1.0, size=(total, *shape)))

    xy = next_block(2, 2)
    cmd, offset, cross, dc = (next_block(2) for _ in range(4))
    is_dc = next_block() < -0.75 if not control else torch.arange(total) < control
    pattern = next_block(8).argsort(1)
    signs = torch.tensor(
        [[1 if i & r else -1 for r in (4, 2, 1)] for i in range(8)], dtype=torch.double
    )
    grid = 0.62 * signs[pattern] + 0.13 * next_block(8, 3)
    iid = 0.82 * next_block(8, 3)
    x = torch.where(next_block()[:, None, None] >= 0, iid, grid)
    q = 0.85 * next_block(1, 3)

    def rules(v):
        a, b, u = v.unbind(-1)
        result = []
        for i in range(2):
            r, s = xy[:, i].unbind(-1)
            drift = (
                (a * r[:, None] + b * s[:, None])
                * 0.49
                / (r.abs() + s.abs()).clamp_min(1.0)[:, None]
            )
            inc = u * (0.23 * cmd[:, i, None] + 0.08 * (a if i else b) * cross[:, i, None])
            result.append(
                torch.where(
                    is_dc[:, None], 0.49 * dc[:, i, None], drift + inc + 0.13 * offset[:, i, None]
                )
            )
        return torch.stack(result, 2)

    return dict(x=x, y=rules(x), q=q, answer=rules(q))


def inputs(c, i):
    b, n = c["batch"], c["steps"]
    expected = samples(c["lessons"][i], b * n, 0)
    expected = {k: t.reshape(n, b, *t.shape[1:]) for k, t in expected.items()}
    files = {
        role: from_disk(Path(role) / f"{i}.npz") for role in ("init", "start", "finish", "predict")
    }
    for key, sel in (
        ("init", slice(1)),
        ("start", slice(n // 2 + 1)),
        ("finish", slice(n // 2, n)),
    ):
        close(files[key], {k: v[sel] for k, v in expected.items()})
    exact(files["init"], {k: v[:1] for k, v in files["start"].items()})
    exact(
        {k: v[-1] for k, v in files["start"].items()}, {k: v[0] for k, v in files["finish"].items()}
    )
    exam = samples(c["questions"][i], c["control"] + c["trials"], c["control"])
    answer = exam.pop("answer")
    close(files["predict"], exam)
    assert files["predict"].keys() == {"x", "y", "q"}
    observed = torch.cat(
        (
            expected["x"].reshape(-1, 3),
            expected["q"].reshape(-1, 3),
            exam["x"].reshape(-1, 3),
            exam["q"].reshape(-1, 3),
        )
    )
    assert len(np.unique(observed.numpy(), axis=0)) == len(observed)
    assert all(t.abs().max() <= 1 for t in list(expected.values()) + list(exam.values()) + [answer])
    return files, answer


def probe(c, kind, prior, raw, index):
    p = {k: v.clone().requires_grad_() for k, v in prior["model"].items()}
    data = {k: v[index] for k, v in raw.items()}
    a, b, counts, reg = ref.predict(c, kind, p, data["x"], data["y"], data["q"])
    loss = torch.stack([(z - data["answer"]).square().mean() for z in (a, b)])
    g = dict(
        zip(
            p,
            torch.autograd.grad((loss[0] + loss[1]) / 2 + c["balance"] * reg, tuple(p.values())),
            strict=True,
        )
    )
    t = prior["t"] + 1
    step = c["lr"] if t <= 3 * c["steps"] // 4 else c["lr"] * 0.25
    m = {k: 0.9 * prior["m"][k] + 0.1 * v for k, v in g.items()}
    v = {k: 0.999 * prior["v"][k] + 0.001 * a.square() for k, a in g.items()}
    update = {
        k: p[k].detach() - step * (m[k] / (1 - 0.9**t)) / ((v[k] / (1 - 0.999**t)).sqrt() + 1.0e-8)
        for k in p
    }
    after = dict(t=t, model=update, m=m, v=v)
    return dict(
        own=a.detach(),
        common=b.detach(),
        hist=counts,
        balance=reg.item(),
        loss=loss.detach(),
        grad=g,
        after=after,
    )


def references(c, data):
    x, y, q = [data[k] for k in ("x", "y", "q")]

    def extend(z):
        return torch.column_stack((z, torch.ones(len(z), 1, dtype=z.dtype), z[:, :2] * z[:, 2:]))

    n = len(x)
    matrix = extend(x.flatten(0, 1)).reshape(n, 8, 6)
    f = torch.cat((matrix, torch.eye(6, dtype=x.dtype)[None].expand(n, -1, -1) * c["l2"] ** 0.5), 1)
    coef = torch.linalg.lstsq(f, torch.cat((y, y.new_zeros(n, 6, 2)), 1), driver="gels").solution
    nearest = y[torch.arange(n), torch.linalg.vector_norm(x - q, dim=2).argmin(1)]
    return dict(
        analytic=extend(q[:, 0]).unsqueeze(1) @ coef,
        near=nearest[:, None],
        mean=y.sum(1, True) / 8,
        empty=torch.zeros(n, 1, 2, dtype=x.dtype),
    )


def accuracy(est, answer, t):
    return {
        k: [float(z[:t].mean()), float(z[t:].mean())]
        for k, x in est.items()
        for z in [(x - answer).square()]
    }


def unit(c, kind, series, i, stats, files, answer, baseline):
    file = f"{i}-{kind}.pt"
    rows = {phase: score[series, i, kind] for phase, score in stats.items()}
    seen = ref.init(c, kind, c["seeds"][i])
    a = Path("init") / series / file
    origin = load(a)
    saved = origin["state"]
    assert saved["t"] == 0
    close(saved["model"], seen)
    for k in ("m", "v"):
        exact(saved[k], {q: torch.zeros_like(v) for q, v in seen.items()})
    weights = sum(v.numel() for v in seen.values())
    assert rows["init"]["num"] == weights and rows["init"]["bundle"]["digest"] == stamp(a)
    prior = a
    curves = []
    total = 0.0
    roll = []
    for phase in ("start", "finish"):
        folder = Path(phase) / series
        report = rows[phase]
        assert stamp(folder / file) == stamp(prior)
        prior = folder / ("next-" + file)
        check = folder / ("proof-" + file)
        assert report["bundle"]["digest"] == stamp(prior) and report["proof"]["digest"] == stamp(
            check
        )
        state = load(folder / file)
        proof = load(check)
        assert report["exact"] and report["stop"] == report["origin"] + c["mid"]
        assert state["state"]["t"] == report["origin"] == (0 if phase == "start" else c["mid"])
        assert proof["before"]["t"] == report["stop"] - 1
        exact(state["probe"], proof["first"])
        close(proof["first"], probe(c, kind, state["state"], files[phase], 0))
        close(proof["last"], probe(c, kind, proof["before"], files[phase], c["mid"] - 1))
        if phase == "start":
            result = load(prior)["state"]
        else:
            result = dict(model=load(prior), **load(folder / ("optimizer-" + file)))
        exact(proof["last"]["after"], result)
        assert result["t"] == report["stop"]
        assert all(a.isfinite().all() for a in result["model"].values())
        assert sum(x["count"] for x in report["curves"]) == c["mid"]
        curves += report["curves"]
        total += sum(x["seconds"] for x in report["curves"])
        roll.append(report["usage"])
        if kind.startswith("moe"):
            assert [sum(o) for o in report["usage"]] == [
                c["mid"] * j for j in (288, 288, 32, 32, 256, 256)
            ]
        else:
            assert not report["usage"]
    path = Path("predict") / series
    assert stamp(path / file) == stamp(prior)
    p = load(path / file)
    summary = rows["predict"]
    test = path / ("answer-" + file)
    assert stamp(test) == summary["bundle"]["digest"]
    actual = load(test)
    data = files["predict"]
    x, y, q = [data[s] for s in ("x", "y", "q")]
    a, b, counts, _ = ref.predict(c, kind, p, x, y, q)
    assert counts == summary["counts"]
    one, two, *_ = ref.predict(c, kind, saved["model"], x, y, q)
    n = c["control"]
    shuffled = torch.cat((y[:n].roll(1, 0), y[n:].roll(1, 1)))
    bad, broken, *_ = ref.predict(c, kind, p, x, shuffled, q)
    controls = dict(
        own=a, common=b, random_own=one, random_common=two, wrong_own=bad, wrong_common=broken
    )
    if kind == "ipom":
        for mode in ("state", "command", "memory"):
            controls[mode] = ref.predict(c, kind, p, x, y, q, mode)[0]
    if kind == "mono":
        controls["inverted"] = ref.predict(c, kind, p, x, y, -q)[0]
    close(actual, controls)
    mse = accuracy(actual, answer, n)
    ok = {}
    for k in ("own", "common"):
        constant, dynamic = mse[k]
        ok[k] = constant <= min(0.025, baseline["empty"][0] * 0.5) and dynamic < min(
            mse["random_" + k][1], mse["wrong_" + k][1]
        )
    timing = np.asarray(summary["prices"]) * 1.0e3
    assert timing.shape == (8, 2) and np.isfinite(timing).all() and timing.min() > 0
    return dict(
        series=series,
        method=kind,
        group=i,
        params=weights,
        nonzero=sum(int((p[k] != v).sum()) for k, v in saved["model"].items()),
        bytes=(path / file).stat().st_size,
        loss=mse,
        eligible=ok,
        ms=np.percentile(timing, [50, 95], axis=0).tolist(),
        trained=total,
        curves=curves,
        memory=max(v["memory"]["peak"] for v in rows.values()),
        routes=roll,
        sha=stamp(path / file),
    )


def audit():
    c = read("config.json")
    cases = len(c["seeds"]) * 12
    stats = {}
    spec = {k: v for k, v in c.items() if k not in ("lessons", "questions")}
    for stage in ("init", "start", "finish", "predict"):
        data = read(Path(stage) / "stats.json")
        rows = data["rows"]
        assert read(Path(stage) / "config.json") == spec
        stats[stage] = {(row["series"], row["group"], row["method"]): row for row in rows}
        assert len(rows) == len(stats[stage]) == cases
    denied = False
    try:
        close(torch.ones(2, dtype=torch.double), torch.zeros(2, dtype=torch.double))
    except AssertionError:
        denied = True
    assert denied
    results = []
    controls = []
    for j in range(len(c["seeds"])):
        files, answer = inputs(c, j)
        base = load(Path("predict") / f"base-{j}.pt")
        close(base, references(c, files["predict"]))
        scores = accuracy(base, answer, c["control"])
        controls.append(scores)
        for series, widths in c["series"].items():
            for method in c["methods"]:
                results.append(
                    unit(dict(c, widths=widths), method, series, j, stats, files, answer, scores)
                )
    assert len(results) == cases
    return dict(
        rows=results,
        controls=controls,
        denied=denied,
        error=ERROR,
        maximum=LIMIT,
        eligible=sum(sum(item["eligible"].values()) for item in results),
        analytic=all(max(v["analytic"]) <= 0.005 for v in controls),
    )


if __name__ == "__main__":
    print(json.dumps(audit(), allow_nan=False, separators=(",", ":")))
