"""Choose an offset for a shared calibration target without leaking other candidates."""

import torch

from ipom import Access, Call, Change, Region, Schema, Session, run_alternatives


def score(inputs, state):
    predicted = inputs["position"] + inputs["offset"]
    # Both gauges belong to one instrument. One branch cannot average the other offsets.
    error = (predicted.mean(0) - 1.0).square().expand_as(predicted)
    return Change({"cost": error})


def main():
    length = Schema("position", 1, "mm", "table")
    error = Schema("mean squared error", 1, "mm²", "table")
    cell = Session(
        "workbench",
        {
            "start": Access("gauges", length, ("calibrate",), observed=True),
            "offset": Access("lever", length, ("calibrate",), observed=True),
            "result": Access("score", error, writers=("calibrate",)),
        },
        batch=2,
    )
    cell.install(
        Region("calibrate", "1", {"position": length, "offset": length}, {"cost": error}), score
    )
    call = Call("calibrate", {"position": "start", "offset": "offset"}, {"cost": "result"})
    gauges = torch.tensor([[0.125], [0.375]], dtype=torch.float64)
    cell.observe("start", gauges, source="reading")
    cell.observe("offset", torch.zeros_like(gauges), source="initial")
    values = (0.5, 0.75, 1.0)
    branches = [
        cell.imagine(f"setting{i}", offset=torch.full_like(gauges, value))
        for i, value in enumerate(values)
    ]
    try:
        run_alternatives(branches, call, max_rows=6)
        costs = [branch.read("result")[0, 0].item() for branch in branches]
    finally:
        for branch in branches:
            branch.cancel()
    if "result" in cell.addresses() or costs != [0.0625, 0.0, 0.0625]:
        raise RuntimeError("unexpected calibration result")
    best = min(range(len(values)), key=costs.__getitem__)
    print(f"Suggested offset: {values[best]:.2f} mm. The starting cell is unchanged.")


if __name__ == "__main__":
    main()
