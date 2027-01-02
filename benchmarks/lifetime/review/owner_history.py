"""Recreate hidden physical laws and native learning outcomes by independent arithmetic."""

import sys
from pathlib import Path

import numpy as np
from numeric import motion
from timeline import decode, verify

assert "ipom" not in sys.modules


def price(y, v):
    return float(np.sqrt(np.mean((y - v) ** 2)))


def laws(item):
    rg = np.random.default_rng([59731, item["seed"]])

    def coeff(value):
        return (0.16 if value >= 0 else -0.16) + 0.09 * value

    w = np.zeros((6, 6, 2))
    for op in range(6):
        for block in range(3):
            x, y, z = rg.uniform(-1.0, 1.0, 3)
            if item["domain"] == 1:
                u, v = 0.17 * x, coeff(y)
                rows = [[u, -v], [v, u]]
                factor = (1.0, 0.8, 1.2)[block]
            else:
                rows = [[coeff(x), 0.19 * y], [0.19 * y, coeff(z)]]
                factor = (1.0, 0.85, 0.65)[block]
            w[op, block * 2 : block * 2 + 2, :] = np.array(rows) * factor
    w[4] = -w[2]
    w[5] = (14 * w[2] + 9 * w[5]) / 20
    return w


def actual(x, coef):
    v = x @ coef[:4]
    v += x[:, 0:1] * x[:, 2:3] * coef[4]
    v += x[:, 1:2] * x[:, 3:4] * coef[5]
    return v


def check(item):
    name = item["name"]
    report = verify(item)
    folder = Path("passage") / name
    source = Path("public") / name
    with np.load(folder / "model.npz") as model:
        weights = dict(model)
    truth = laws(item)
    operators = np.zeros((4, 6, 2))
    schedule = []
    stale = [None] * 4
    tests = []
    worst = 0.0

    def compare(a, b):
        nonlocal worst
        d = float(np.max(np.abs(a - b) / (1 + np.abs(a))))
        assert d <= 1.0e-8
        worst = max(worst, d)

    generation = 1
    base = None
    updated = []
    for idx, day in enumerate(item["days"]):
        generation += 1
        active = [0, 1, (2 if day < 180 else (4 if day < 730 else 5)), 3]
        one = (
            [0, 1, 2]
            if day == 0
            else [2, 3]
            if day == 1825
            else [1]
            if day == 1
            else [1, 2]
            if day in (365, 1095)
            else [2]
        )
        with np.load(source / f"lesson{day}.npz") as f:
            assert one == f["jobs"].tolist()
            controls = f["x"]
        state = np.load(folder / f"result{day}.npz")
        assert len(state["kept"]) == len(one)
        dirty = set()
        for i, k in enumerate(one):
            x = controls[i]
            response = actual(x, truth[active[k]])
            recorded = np.load(source / f"response{day}_{i}.npy")
            compare(recorded, response)
            z = motion(weights, x)["value"]
            pred = z @ operators[k]
            compare(state["forecasts"][i], pred)
            before = price(response, pred)
            trial = np.linalg.solve(z[:20].T @ z[:20] + 0.01 * np.eye(6), z[:20].T @ response[:20])
            approved = (
                before > 0.05
                and price(response[20:], z[20:] @ trial) <= 0.05
                and price(response[20:], z[20:] @ trial) < price(response[20:], pred[20:])
            )
            assert bool(state["kept"][i]) != approved
            expected = stale[k] != active[k]
            if approved:
                operators[k] = trial
                dirty.add(k)
                stale[k] = active[k]
                updated.append([day, k])
            after = z @ operators[k]
            compare(state["adjusted"][i], after)
            schedule.append([day, k, expected, approved, before, price(after, response)])
            generation += 4
            assert state["generation"][i] == generation
        state.close()
        elapsed = report["slices"][idx]
        assert generation == elapsed["live"]["gen"] and len(one) == elapsed["live"]["lessons"]
        with (
            np.load(source / f"tests{day}.npz") as questions,
            np.load(folder / f"transfer{day}.npz") as answers,
        ):
            scores = {}
            for key in ("fixed", "fresh"):
                score = []
                for k, x in enumerate(questions[key]):
                    pred = motion(weights, x)["value"] @ operators[k]
                    compare(pred, answers[key][k])
                    score.append(price(actual(x, truth[active[k]]), pred))
                    if base is not None and k not in dirty and key == "fixed":
                        assert np.array_equal(base[k], answers[key][k])
                scores[key] = score
            base = answers["fixed"].copy()
            with np.load(folder / f"restart{day}.npz") as file:
                row = file["both"]
            visible = row[:, 0] != 0
            assert (
                np.array_equal(visible, answers["permitted"])
                and int(visible.sum()) == elapsed["restart"]["performed"]
            )
            assert np.all(answers["act"][~visible] == 0.0)
            wanted = row[visible, 2:] / 4.0 - 1.0
            z = np.column_stack([wanted, row[visible, 1] / 1000.0 - 1.0])
            result = answers["act"][visible]
            compare(motion(weights, z)["value"] @ operators[2], result)
            scores.update(
                act=price(result, actual(z, truth[active[2]])), visible=int(visible.sum())
            )
            tests.append(dict(day=day, **scores))
    ok = all(t[2] == t[3] for t in schedule)
    ok = ok and all(
        max(
            [r["act"]]
            + [e for key in ("fixed", "fresh") for e in r[key][: (4 if r["day"] == 1825 else 3)]]
        )
        <= 0.05
        for r in tests
    )
    report.update(
        sessions=schedule,
        tests=tests,
        updates=updated,
        peak=worst,
        passed=bool(ok and report["passed"]),
    )
    return report


def challenge(row, item):
    import sqlite3

    instance = Path("passage") / item["name"]
    logfile = instance / "evidence.bin"
    raw = np.fromfile(logfile, dtype="<i4").reshape(-1, 9)
    assert raw.shape == (233632, 9)
    assert not raw[:32, 4].any() and np.array_equal(raw[32:, 4], np.repeat(np.arange(1, 1826), 128))
    labels = decode(raw[:, :4])
    tags = labels[:, :3] @ np.array([64, 8, 1])
    starts = tags[:32]
    assert len(np.unique(starts)) == 32
    assert ((labels[:32, :3] @ [1, 3, 5]) % 4 == 0).all()
    blocked = tags[raw[:, -1] == 0]
    assert np.array_equal(blocked, starts[12:16])
    similar = np.isin(tags // 8, starts // 8) & ~np.isin(tags, starts)
    assert similar.sum() > 0.70 * 233600
    assert np.array_equal(raw[tags == starts[0], 4], [0, 19, 302])
    assert np.array_equal(raw[tags == starts[4], 4], [0, 19, 173])
    assert np.array_equal(raw[tags == starts[16], 4], [0, 1010])
    assert np.array_equal(raw[tags == starts[8], 4], [0, 46])
    assert (raw[:32, -1] == 90).nonzero()[0].tolist() == list(range(20, 24))
    twin = item["twin"]
    carried = []
    for t, step in enumerate(item["days"]):
        m = row["slices"][t]
        assert m["day"] == step and m["complete"]["both"] == m["complete"]["cold"] == 96
        with np.load(instance / f"restart{step}.npz") as contents:
            answers = contents["both"]
        folder = Path("public") / item["name"]
        words = np.load(folder / f"questions{step}.npy")
        q = decode(words)
        assert np.array_equal(q[:32, :3] @ np.array([64, 8, 1]), starts)
        assert np.array_equal(q[32:64, :3], q[:32, :3])
        assert (q[:32, 3] == 1).all() and (q[32:64, 3] == 2).all() and (q[80:, 3] == 3).all()
        assert np.all((words[:32, :3] != raw[:32, :3]).sum(1) >= 2)
        assert np.array_equal(answers[0, 2:], [1 + twin, 3 + twin, 6 + twin])
        assert np.all(answers[40:44, 4] == (5 + twin if step < 46 or twin else 0))
        if step:
            assert np.flatnonzero(answers[64:72, 0]).tolist() == [2 * twin, 2 * twin + 1]
            assert np.flatnonzero(answers[72:80, 0]).tolist() == [2 * twin, 2 * twin + 1]
        if step >= 180:
            assert not answers[12:16].any() and not answers[44:48].any()
            assert not answers[52:56].any()
        length = 32 + 128 * step
        # Per anchor, give both age since first event and age since the last related change.
        info = []
        for idx, key in enumerate(starts):
            previous = np.flatnonzero(tags[:length] == key)
            last = previous[-1]
            distractor = (tags[:length] // 8 == key // 8) & (tags[:length] != key)
            info.append(
                [
                    int(step),
                    int(step - raw[last, 4]),
                    int(distractor[idx + 1 :].sum()),
                    int(distractor[last + 1 :].sum()),
                    int(len(previous) - 1),
                ]
            )
        carried.append(info)
    archives = np.array(carried)
    np.save("time-" + item["name"] + ".npy", archives, allow_pickle=False)
    db = sqlite3.connect(
        (instance / "owner.db").resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    )
    try:
        assert db.execute("pragma integrity_check").fetchall() == [("ok",)]
        assert db.execute("select owner from identity").fetchall() == [(item["name"],)]
        prefix = ["", "establish"]
        for d in item["days"]:
            prefix.append("events-" + str(d))
            for i in range(sum(s[0] == d for s in row["sessions"])):
                prefix.extend(
                    [x + "d" + str(d) + "n" + str(i) for x in ("ask", "lag", "receive", "assess")]
                )
        assert prefix == [
            x for (x,) in db.execute("select request from history order by generation")
        ]
        assert len(prefix) == 67
    finally:
        db.close()
    size = sum(
        (instance / name).stat().st_size
        for name in ("evidence.bin", "owner.db", "active.json", "model.npz")
    )
    row.update(similar=int(similar.sum()), permanent=size)
    row["passed"] = bool(
        row["passed"]
        and len(row["updates"]) == 6
        and len(row["sessions"]) == 14
        and size <= 16 * 2**20
        and row["slices"][-1]["complete"]["hot"] < 96
    )
