# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Pure fitted actor. No symbolic laws or held answers."""

import ctypes
import json
import sys
from pathlib import Path
from time import perf_counter

zero = perf_counter()
site, target, algorithms, role = sys.argv[1:]
sys.path[:0] = [target, site, algorithms]
import networks
import numpy as np
import torch
import train

import ipom

assert Path(ipom.__file__).parent == Path(target) / "ipom" and sys.flags.isolated
assert "material" not in sys.modules and torch.get_num_threads() == 1
torch.use_deterministic_algorithms(True)


def ram():
    q = (ctypes.c_size_t * 12)()
    q[0] = ctypes.sizeof(q)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(q), ctypes.sizeof(q)
    )
    return dict(peak=int(q[1]), live=int(q[2]), private=int(q[9]))


def read(i):
    with np.load(f"{i}.npz", allow_pickle=False) as f:
        fields = {"x", "y", "q"}
        if role != "predict":
            fields.add("answer")
        assert set(f) == fields
        return {k: torch.from_numpy(x) for k, x in f.items()}


def run():
    begin = perf_counter()
    config = json.loads(Path("config.json").read_bytes())
    records = []
    for g, _seed in enumerate(config["seeds"]):
        data = read(g)
        for shift in range(2):
            series = ("size", "work")[(shift + g) % 2]
            c = dict(config, widths=config["series"][series])
            if role == "predict" and shift == 0:
                train.package(Path(f"base-{g}.pt"), train.baseline(**data, c=c))
            for j in range(len(c["methods"])):
                kind = c["methods"][(j + g + shift * 3) % 6]
                # Separate directories by series. The model index stays bound to the stream.
                import os

                root = Path.cwd()
                try:
                    os.chdir(root / series)
                    if role == "predict":
                        row = train.forecast(ipom, networks, c, g, kind, data, ram)
                    else:
                        row = train.learn(ipom, networks, c, g, kind, data, role, ram)
                finally:
                    os.chdir(root)
                records.append(dict(group=g, method=kind, series=series, **row))
                print(role, g, series, kind, round(row["elapsed"], 4), flush=True)
    with Path("stats.json").open("x", encoding="utf8") as f:
        json.dump(
            dict(rows=records, seconds=perf_counter() - begin, cold=begin - zero, memory=ram()),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    run()
