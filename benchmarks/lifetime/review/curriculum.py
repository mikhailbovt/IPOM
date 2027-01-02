# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Read the curriculum, exclusion grid, restored fits and sealed test predictions."""

import json
import sys
from pathlib import Path

sys.path[:0] = sys.argv[1:3]
import numpy as np
import torch
from numeric import motion, names

assert "ipom" not in sys.modules and "front" not in sys.modules
rng = np.random.default_rng(46111303)
maps = [np.argsort(rng.permutation(n)) // 2 for n in (16, 16, 16, 8)]


def retrieve(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def ground(words):
    return np.stack([v[words[..., i]] for i, v in enumerate(maps)], axis=-1)


def split(valid):
    return (valid[..., 0] + 3 * valid[..., 1] + 5 * valid[..., 2]) % 4 == 0


def measure(i):
    with np.load(Path("practice") / f"kernel{i}.npz") as f:
        w = dict(f)
    last = retrieve(Path("finish") / f"next{i}.pt")
    assert set(w) == set(last["model"])
    for key in w:
        assert np.array_equal(w[key], last["model"][key].numpy())
    assert len(last["optimizer"]["state"]) == len(w) == 30
    assert all(row["step"].item() == 900 for row in last["optimizer"]["state"].values())
    for previous, current in (("init", "start"), ("start", "finish")):
        for field in ("", "check"):
            assert (Path(previous) / f"next{field}{i}.pt").read_bytes() == (
                Path(current) / f"{field}{i}.pt"
            ).read_bytes()
    initial = retrieve(Path("init") / f"next{i}.pt")
    assert all((t.numpy() != w[k]).any() for k, t in initial["model"].items())
    history = []
    for stage in ("start", "finish"):
        with np.load(Path(stage) / f"{i}.npz") as f:
            assert np.array_equal(ground(f["words"]), f["labels"])
            assert not split(f["labels"]).any()
            z = f["motor"]
            assert np.array_equal(np.concatenate([z, z[..., :2] * z[..., 2:]], -1), f["y"])
        history.append(np.load(Path(stage) / f"curve{i}.npy", allow_pickle=False))
    curve = np.vstack(history)
    assert curve.shape == (900, 2) and np.isfinite(curve).all()
    root = Path("practice")
    with np.load(root / f"{i}.npz") as f:
        labels = ground(f["words"])
        assert len(labels) == 8192 and split(labels).all()
        assert len(np.unique(f["words"], axis=0)) == 8192
        z = f["motor"]
        target = np.column_stack((z, z[:, 0] * z[:, 2], z[:, 1] * z[:, 3]))
        assert target.shape == (4096, 6)
        cues = f["words"]
    worst = 0.0
    cases = []
    errors = []
    with np.load(root / f"observed{i}.npz") as f:
        for what in ("", "observation", "request"):
            predicted, reader = names(w, cues, what)
            assert np.array_equal(predicted, f[what + "labels"])
            cases.append(int((predicted == labels).all(1).sum()))
            drive = motion(w, z, what)
            errors.append(float(np.sqrt(((drive["value"] - target) ** 2).mean())))
            for task, items in (("cue", reader), ("motor", drive)):
                for key, v in items.items():
                    got = f[what + task + key]
                    delta = np.abs(got - v) / (1 + np.abs(v))
                    assert delta.max() <= 1.0e-9
                    worst = max(worst, float(delta.max()))
    ok = (
        cases[0] == 8192
        and max(cases[1:]) <= 2048
        and errors[0] <= 0.1
        and min(errors[1:]) >= 2 * errors[0]
    )
    return dict(
        correct=cases,
        rmse=errors,
        worst=worst,
        passed=ok,
        size=sum(a.nbytes for a in w.values()),
        begin=curve[0].tolist(),
        end=curve[-1].tolist(),
    )


if __name__ == "__main__":
    rows = [measure(j) for j in range(len(json.loads(Path("seeds.json").read_bytes())))]
    print(json.dumps(dict(rows=rows, passed=all(row["passed"] for row in rows)), allow_nan=False))
