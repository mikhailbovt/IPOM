"""Exact support and physical-input separation. Does not call an evaluated actor."""

import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np


def triples(x):
    data = np.ascontiguousarray(x, dtype="<f8").reshape(-1, 3).copy()
    assert np.isfinite(data).all()
    data[data == 0.0] = 0.0
    return data.view(np.dtype([("a", "<f8"), ("b", "<f8"), ("u", "<f8")])).reshape(-1)


def hits(bank, probe):
    loc = np.searchsorted(bank, probe)
    return int(np.count_nonzero(bank[np.minimum(loc, len(bank) - 1)] == probe))


def main(args):
    array = np.arange(30, dtype=np.float64).reshape(10, 3)
    second = array[::-1].copy()
    second[9, 0] = -0.0
    second[4, 1] += 0.00001
    assert hits(np.sort(triples(array)), triples(second)) == 9
    if not args:
        print(json.dumps(dict(control=True)))
        return
    exam, train, lib = map(Path, args)
    c = json.loads((exam / "config.json").read_bytes())
    train_cfg = json.loads((train / "config.json").read_bytes())
    assert len(set(train_cfg["lessons"] + train_cfg["questions"])) == 64
    assert {seed for family in c["worlds"] for seed in family}.isdisjoint(
        train_cfg["lessons"] + train_cfg["questions"] + train_cfg["seeds"]
    )
    spec = spec_from_file_location("mechanism", lib)
    oracle = module_from_spec(spec)
    spec.loader.exec_module(oracle)
    example = oracle.reference(c)
    import torch

    supports = [x["x"].numpy().reshape(-1, 3) for x in example["lessons"]]
    paths = []
    for task, route in (
        ("main", [0, 1]),
        ("other", [2, 1]),
        ("main", [3, 1]),
        ("long", [4, 3, 2, 1]),
    ):
        s = example["tasks"][task]
        value = s["value"][:, None].expand(-1, 2, -1, -1)
        for j, region in enumerate(route):
            z = torch.cat((value, s["commands"][..., j : j + 1]), -1)
            paths.append(z.numpy().reshape(-1, 3))
            value = example["actual"](region, z)
    obs = triples(np.vstack(supports))
    requests = triples(np.vstack(paths))
    assert hits(np.sort(obs), requests) == 0
    test = np.unique(np.r_[obs, requests])
    assert len(obs) == 512 * 40 and len(requests) == 512 * 4 * 10
    assert len(np.unique(obs)) == len(obs)
    amounts = dict(start=0, finish=0, predict=0)
    for g in range(len(train_cfg["lessons"])):
        for phase in amounts:
            with np.load(train / phase / (str(g) + ".npz"), allow_pickle=False) as record:
                # The last batch of "start" is used again at the split solely as a deterministic control.
                take = slice(0, 480) if phase == "start" else slice(None)
                for key in ("x", "q"):
                    z = triples(record[key][take])
                    assert hits(test, z) == 0, (phase, key, g)
                    amounts[phase] += len(z)
    assert sum(amounts.values()) == 32 * 9 * (15360 + 384)
    print(
        json.dumps(
            dict(
                control=True,
                lessons=amounts,
                held_support=len(obs),
                held_queries=len(requests),
                unique=len(test),
                overlap=0,
            )
        )
    )


if __name__ == "__main__":
    main(sys.argv[2:])
