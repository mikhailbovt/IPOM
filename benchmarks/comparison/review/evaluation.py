# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Independent prefix replay, typed evidence census and complete-case scoring."""

import json
import sys
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path[:0] = sys.argv[1:3]
import cold as cached
import numpy as np
import torch
from charges import charges, need

spec = spec_from_file_location("laws", sys.argv[3])
laws = module_from_spec(spec)
spec.loader.exec_module(laws)
assert {"ipom", "episodes", "networks", "operator_trial", "station_control"}.isdisjoint(sys.modules)
torch.use_deterministic_algorithms(True)
assert torch.get_num_threads() == 1
ORDER = ("initial", "change", "replay", "acquire")
TASKS = (("initial", "main"), ("initial", "other"), ("change", "main"), ("acquire", "long"))
EDIT = {
    "initial": {"cell0": 0, "cell1": 1, "cell2": 2},
    "change": {"cell0": 3},
    "replay": {},
    "acquire": {"cell3": 4},
}
LIMIT = 1.0e-7


def digest(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def rules(role):
    mapping = {}
    for name in ORDER:
        mapping.update(EDIT[name])
        if name == role:
            return mapping
    raise ValueError(role)


def diff(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == torch.double
    if not a.numel():
        return 0.0
    v = ((a - b).abs() / (1 + a.abs())).max().item()
    assert v <= LIMIT, ("numerical", v)
    return v


def fields(obj):
    if isinstance(obj, torch.Tensor):
        return (obj.dtype, obj.shape, obj.numpy().tobytes())
    if isinstance(obj, dict):
        return {k: fields(v) for k, v in obj.items()}
    return obj


def population(config):
    data = laws.reference(config)
    n = len(data["seeds"])
    assert len(set(data["seeds"])) == n
    assert n == sum(len(g) for g in config["worlds"]) and len(set(data["groups"])) == 2
    incoming = []
    for stage in ORDER:
        assert read(Path(stage) / "actor.json") == config["actor"]
        payload = load(Path(stage) / "data.pt")
        assert set(payload) == {"observed", "questions"}
        assert payload["observed"].keys() == EDIT[stage].keys()
        for key, index in EDIT[stage].items():
            item = payload["observed"][key]
            assert set(item) == {"x", "y"}
            for field in item:
                assert item[field].untyped_storage().nbytes() == item[field].numel() * 8
                assert diff(data["lessons"][index][field], item[field]) < 1.0e-12
            data["lessons"][index] = item
            incoming.append(item["x"].flatten(0, 1))
        assert set(payload["questions"]) == ({"long"} if stage == "acquire" else {"main", "other"})
        for k, items in payload["questions"].items():
            ref = data["tasks"][k]
            assert items.keys() == ref.keys()
            for name in items:
                if name == "chain":
                    assert items[name] == ref[name]
                else:
                    assert diff(items[name], ref[name]) < 1.0e-12
                    assert items[name].untyped_storage().nbytes() == items[name].numel() * 8
            if stage in ("change", "replay"):
                assert fields(ref) == fields(items)
            data["tasks"][k] = items
    assert len(torch.cat(incoming, 0).unique(dim=0)) == 40 * n
    return data


def physical(data, stage, k):
    q = data["tasks"][k]
    value = q["value"][:, None].repeat(1, 2, 1, 1)
    rows = []
    for j, owner in enumerate(q["chain"]):
        z = torch.cat([value, q["commands"][..., j : j + 1]], -1)
        value = data["actual"](rules(stage)[owner], z)
        rows.append(value)
    return torch.stack(rows, dim=3)


def forecast(data, c, p, role, kind, mode, capsule, memory, task, item):
    given = data["tasks"][task]
    path = given["chain"]
    if mode == "reverse":
        path = path[::-1]
    record = {k: digest(cached.pack(capsule[k])) for k in path}
    plan = sorted([list(a) for a in record.items()])
    len(path)
    value = given["value"][:, None].expand(-1, 2, -1, -1)
    predictions = []
    activation = []
    for j, name in enumerate(path):
        command = given["commands"][..., j : j + 1]
        inp = torch.cat([value, command], dim=3)
        index = rules(role)[name]
        pieces = [
            cached.predict(
                c, p, kind, mode, data["lessons"][index], memory[index][0], branch.contiguous()
            )
            for branch in inp.split(1, 1)
        ]
        value = torch.cat([q[0] for q in pieces], 1)
        usage = [q[1] for q in pieces]
        predictions.append(value)
        activation.append(usage)
    raw = torch.stack(predictions, dim=3)
    error = diff(raw, item["values"])
    if mode in ("noreason", "command", "nowrite"):
        for v in (raw, item["values"]):
            need(fields(v[:, 0]) == fields(v[:, 1]), "lost invariance without action or memory")
    fit = item["values"][:, :, :, -1] - given["goal"].unsqueeze(1)
    price = (fit[..., 0].square() + fit[..., 1].square()) * 0.5
    expected = (price[:, 1] < price[:, 0]).long()
    need(
        torch.equal(item["score"], price)
        and torch.equal(expected, item["choice"])
        and item["choice"].dtype == torch.long
        and item["protected"],
        "acted according to the recorded predictions",
    )
    oracle = (raw[:, :, :, -1] - given["goal"][:, None]).square().mean(-1)
    need(torch.equal(oracle.argmin(1), expected), "recomputed action")
    trace = []
    for j in range(2):
        for step, k in enumerate(path):
            trace.append(
                dict(
                    name=k,
                    branch=f"alt{j}",
                    layer=step,
                    version=record[k],
                    lineage=plan,
                    width=len(record),
                )
            )
    need(trace == item["trace"], "actual call order and closure")
    if kind.startswith("moe_"):
        uses = iter(item["uses"])
        for j in range(2):
            for fields_by_branch in activation:
                for hits in fields_by_branch[j]:
                    row = next(uses)
                    need(
                        sum(row) == 2 * len(given["value"]) * given["value"].shape[1]
                        and len(row) == 4
                        and min(row) >= 0
                        and hits == row,
                        "independent expert calls",
                    )
        need(next(uses, None) is None, "no hidden expert calls")
    else:
        need(not item["uses"], "dense")
    return error


def lifespan(data, settings, meters, c, keys, index, series):
    group, kind, mode = keys
    label = f"{group}-{kind}-{mode}"
    model = f"{group}-{kind}.pt"
    if group < 0:
        expected = "control-" + kind
        p = {}
    else:
        initial = Path("initial") / series / model
        p = load(initial)
        expected = digest(initial.read_bytes())
    previous = None
    active = {}
    memory = {}
    sent = {}
    costs = []
    for role in ORDER:
        root = Path(role) / series
        if group >= 0:
            assert digest((root / model).read_bytes()) == expected
        note = meters[role]["rows"][series][index]
        assert note["tag"] == label and note["predictor"] == expected
        if previous is not None:
            assert (root / ("in-" + label + ".bin")).read_bytes() == previous
        payload = (root / ("out-" + label + ".bin")).read_bytes()
        report = root / ("report-" + label + ".pt")
        assert note["digest"] == digest(payload) and note["size"] == len(payload)
        assert digest(report.read_bytes()) == note["report"]
        record = load(report)
        packet = cached.unpack(payload)
        assert packet.keys() == {"person", "predictor", "memory"}
        assert packet["person"] == label and packet["predictor"] == expected
        mem = packet["memory"]
        assert mem.keys() == rules(role).keys()
        assert list(EDIT[role]) == [q["name"] for q in record["lessons"]["items"]]
        usages = []
        discrepancy = 0.0
        for k, j in rules(role).items():
            if k in EDIT[role]:
                examples = data["lessons"][j]
                state, counts = cached.memory(c, p, kind, mode, examples)
                memory[j] = (state, counts)
                usages += counts
                assert set(mem[k]) == {"source", "state"} and mem[k]["source"] == digest(
                    cached.pack(examples)
                )
                if k in active:
                    assert mem[k]["source"] != active[k]["source"]
                discrepancy = max(discrepancy, diff(state, mem[k]["state"]))
            else:
                assert cached.pack(active[k]) == cached.pack(mem[k])
        assert record["lessons"]["uses"] == usages
        if role == "replay":
            assert previous == payload
        previous, active = payload, mem
        assert set(record["answers"]) == ({"long"} if role == "acquire" else {"main", "other"})
        for k, item in record["answers"].items():
            discrepancy = max(
                discrepancy, forecast(data, c, p, role, kind, mode, mem, memory, k, item)
            )
            if role == "replay" or (role == "change" and k == "other"):
                old = sent["change" if role == "replay" else "initial", k]
                assert all(
                    fields(item[v]) == fields(old[v])
                    for v in ("values", "choice", "score", "trace", "uses")
                )
            sent[role, k] = item
        costs.append(
            charges(
                role, note, packet, p, record, keys, len(data["seeds"]), c, settings, discrepancy
            )
        )
    return sent, costs


def score(data, truth, observed):
    def first(key):
        return observed[key]["values"][:, :, :, 0]

    def delta(x, y):
        return (x - y).square().mean((1, 3))

    old, new = TASKS[0], TASKS[2]
    origin = truth[old][:, :, :, 0]
    fresh = truth[new][:, :, :, 0]
    relevant = delta(fresh, origin) >= 0.01
    before = delta(first(old), fresh)
    after = delta(first(new), fresh)
    improve = (after < before) & (delta(first(old), first(new)) > 0)
    progress = []
    for i, key in enumerate(TASKS):
        actor = observed[key]
        actual = truth[key]
        error = actor["values"] - actual
        peak = (error.abs() / (1 + actual.abs())).amax((1, 3, 4))
        mse = error.square().mean((1, 3, 4))
        goal = data["tasks"][key[1]]["goal"][:, None]
        losses = (actual[:, :, :, -1] - goal).square().mean(-1)
        choice = actor["choice"]
        regret = losses.gather(1, choice[:, None]).squeeze(1) - losses.min(1).values
        critical = (losses[:, 0] - losses[:, 1]).abs() > 0.02
        right = regret == 0
        ok = (peak <= 0.15) & (right | ~critical)
        if i == 2:
            ok = ok & (~relevant | improve)
        take = losses.gather(1, choice[:, None]).squeeze(1)
        swap = losses.gather(1, 1 - choice[:, None]).squeeze(1)
        progress.append(
            dict(
                passed=ok,
                accurate=peak <= 0.15,
                mse=mse,
                worst=peak,
                regret=regret,
                right=right,
                critical=critical,
                essential=right & critical,
                take=take,
                fixed=losses[:, 0],
                opposite=swap,
                oracle=take - regret,
            )
        )
    grid = {k: torch.stack([z[k] for z in progress], dim=2).numpy() for k in progress[0]}
    flags = grid["passed"]
    all_good = flags.all(2)
    grid.update(
        first_error=np.where(all_good, 0, np.argmin(flags, axis=2) + 1).astype("int8"),
        whole=all_good,
        relevant=relevant.numpy(),
        improved=improve.numpy(),
        before=before.numpy(),
        after=after.numpy(),
    )
    return grid


def panel(result, identity, mask, group):
    row = dict(**identity, family=group)
    q = {k: v[mask] for k, v in result.items()}
    first = q["first_error"]
    for j, name in enumerate(("before", "independent", "edited", "transfer")):
        row[name + "_ok"] = int(q["passed"][:, :, j].sum())
        row[name + "_fail"] = int((first == j + 1).sum())
    row.update(
        complete=int(q["whole"].sum()),
        cases=q["whole"].size,
        important=int(q["relevant"].sum()),
        useful=int((q["improved"] & q["relevant"]).sum()),
        decisions=q["right"].size,
        worst=float(q["worst"].max()),
    )
    for k in ("right", "accurate", "critical", "essential"):
        row[k] = int(q[k].sum())
    for k in ("mse", "regret", "take", "fixed", "opposite", "oracle", "before", "after"):
        row[k] = float(q[k].mean())
    return row


@torch.no_grad()
def main():
    config = read("config.json")
    data = population(config)
    g = np.asarray(data["groups"])
    truth = {spec: physical(data, *spec) for spec in TASKS}
    dispatch = config["actor"]
    meters = {k: read(Path(k) / "meter.json") for k in ORDER}
    all_rows = []
    budgets = []
    individuals = []
    names = []
    for series, tags in dispatch["roster"].items():
        c = dict(dispatch, widths=dispatch["series"][series])
        assert all(len(z["rows"][series]) == len(tags) for z in meters.values())
        assert len({tuple(x) for x in tags}) == len(tags)
        for pos, tag in enumerate(tags):
            observed, costs = lifespan(data, config, meters, c, tag, pos, series)
            identity = dict(series=series, group=tag[0], method=tag[1], mode=tag[2])
            names.append(identity)
            trial = score(data, truth, observed)
            individuals.append(trial)
            for k in (-1, 0, 1):
                all_rows.append(
                    panel(trial, identity, np.ones(len(g), dtype=bool) if k < 0 else g == k, k)
                )
            budgets.extend(dict(series=series, **cost) for cost in costs)
    arrays = {k: np.stack([p[k] for p in individuals]) for k in individuals[0]}
    assert np.array_equal(arrays["whole"], arrays["first_error"] == 0)
    assert len(names) == 40 * len(dispatch["seeds"]) + 4
    np.savez("episodes.npz", groups=g, ids=np.array(data["seeds"]), **arrays)
    totals = {s: {k: v for k, v in rec.items() if k != "rows"} for s, rec in meters.items()}
    print(
        json.dumps(
            dict(
                checked=len(names),
                names=names,
                error=max(x["reference_error"] for x in budgets),
                panels=all_rows,
                budgets=budgets,
                meter=totals,
            ),
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
