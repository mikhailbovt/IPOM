# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Four cold calls to the same evaluator with immutable learned parameters."""

import ctypes
import json
import os
import sys
from pathlib import Path
from time import perf_counter

begin = perf_counter()
site, target, nets, legacy, role = sys.argv[1:]
sys.path[:0] = [target, site, str(Path(__file__).parent), nets, legacy]
import networks
import operator_trial
import station_control
import torch

import ipom

assert Path(ipom.__file__).parent == Path(target) / "ipom" and sys.flags.isolated
assert torch.get_num_threads() == 1
assert not {"material", "episodes", "independent", "cold", "laws"}.intersection(sys.modules)
torch.use_deterministic_algorithms(True)


def ram():
    raw = (ctypes.c_size_t * 12)()
    raw[0] = ctypes.sizeof(raw)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(raw), ctypes.sizeof(raw)
    )
    return dict(peak=int(raw[1]), held=int(raw[2]), private=int(raw[9]))


def main():
    root = Path.cwd()
    t = perf_counter()
    config = json.loads(Path("actor.json").read_bytes())
    assert set(config) == {"seeds", "methods", "series", "l2", "eta", "roster"}
    data = torch.load("data.pt", weights_only=True, map_location="cpu")
    assert set(data) == {"observed", "questions"}
    assert all(set(v) == {"x", "y"} for v in data["observed"].values())
    assert all(set(v) == {"value", "commands", "goal", "chain"} for v in data["questions"].values())
    if role == "replay":
        assert not data["observed"]
    start = perf_counter()
    rows = {}
    for label, widths in config["series"].items():
        roster = config["roster"][label]
        box = dict(config=dict(config, widths=widths), inputs=data, roster=roster)
        try:
            os.chdir(root / label)
            rows[label] = operator_trial.perform(ipom, networks, station_control, box, role, ram)[
                "roster"
            ]
        finally:
            os.chdir(root)
    with Path("meter.json").open("x", encoding="utf8") as f:
        json.dump(
            dict(cold=t - begin, load=start - t, run=perf_counter() - start, ram=ram(), rows=rows),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
