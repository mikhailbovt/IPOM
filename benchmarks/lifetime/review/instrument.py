# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Read-only pilot reconstruction without the installed actors or the physical supplier."""

import json
import sqlite3
import sys
from hashlib import sha256
from pathlib import Path

sys.path[:0] = sys.argv[1:3]
import numpy as np
from numeric import motion

assert "ipom" not in sys.modules
AREAS = ["axis", "rotor", "pulse"]
SCENES = (
    ("firstCycle", "sceneA"),
    ("secondCycle", "sceneA"),
    ("interrupt", "sceneB"),
    ("novel", "sceneC"),
    ("later", "sceneD"),
)
PHASES = ("open", "link", "run", "detect", "update", "resume", "cold", "further", "last")


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def view(path):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        assert conn.execute("pragma integrity_check").fetchall() == [("ok",)]
        (owner,) = conn.execute("select owner from identity").fetchall()
        assert owner == (path.parent.name,)
        history = conn.execute(
            "select generation, request,digest from history order by generation"
        ).fetchall()
        assert list(range(len(history))) == [x[0] for x in history]
        return history
    finally:
        conn.close()


def error(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def moves(x, m):
    result = x[:, :2].copy() + x[:, :4] @ m[:4]
    result += x[:, :1] * x[:, 2:3] * m[4] + x[:, 1:2] * x[:, 3:4] * m[5]
    return result


def unfold(position, order, commands, advance):
    first = advance(
        order[0], np.hstack((np.broadcast_to(position, (len(commands), 2)), commands[:, :2]))
    )
    second = advance(order[1], np.hstack((first, commands[:, 2:])))
    return np.stack((first, second), axis=1)


def render(point):
    def mass(v):
        return np.maximum(0.0, 1.0 - abs(4 * v - np.arange(-8, 9)))

    return np.outer(mass(point[1]), mass(point[0])).ravel()


def execute(listing, parameters):
    assert listing.shape == (14,) and listing[-2:].tolist() == [27, 4]
    registers = {}
    for code, index, value in listing[:12].reshape(4, 3):
        assert code == 13 and int(index) == index and 0 <= index < 4 and index not in registers
        registers[int(index)] = value
    volts = np.array([registers[r] for r in range(4)])
    return np.linalg.solve(parameters["bus"].T, volts - parameters["offset"])


def ledger(base, chronicle, identity):
    # Every subsequent generation, including test interruptions, must be accountable.
    log = view(base / "owner.db")
    trace = read(base / "active.json")
    assert trace["owner"] == identity and len(log) == 67
    current = 66
    for _at, (step, path, data) in enumerate(chronicle):
        assert data["base"] == trace
        for event in data["log"]:
            if "key" in event:
                current += 1
                assert event["stamp"]["generation"] == current
                log.append((current, event["key"], event["stamp"]["digest"]))
        assert log[-1][2] == data["head"]["digest"] and current == data["head"]["generation"]
        trace = {k: data[k] for k in ("head", "owner", "image", "mode")}
        assert trace["owner"] == identity
        assert (data["execution"] is not None) == (step == "resume")
        if step == "resume":
            assert data["execution"]["completed"] == 1 and data["execution"]["owner"] == "science"
        if step in ("resume", "last"):
            assert log == view(path / "owner.db") and trace == read(path / "active.json")
            assert digest(base / "model.npz") == digest(path / "model.npz")
        if step == "last":
            assert not data["pending"] and digest(base / "evidence.bin") == digest(
                path / "evidence.bin"
            )
    assert not any(k.startswith("temporary") for _, k, _ in log)
    return current


def check(spec, source):
    identity = spec["name"]
    base = source / identity
    p = load(Path("private") / identity / "private.npz")
    W = load(base / "model.npz")
    pre = Path("train") / identity
    post = Path("cold") / identity
    logs = []
    a = {}
    traces = {}
    for i, phase in enumerate(PHASES):
        folder = pre if i < 6 else post
        file = phase + "In.npz"
        assert digest(folder / file) == digest(Path("private") / identity / file)
        result = load(folder / (phase + "Out.npz"))
        if phase == "last":
            for k in ("rights", "route", "archive", "old0", "old1", "old2", "old3"):
                assert np.array_equal(a[k], result.pop(k))
        assert a.keys().isdisjoint(result.keys())
        a.update(result)
        traces[phase] = read(folder / (phase + "Trace.json"))
        logs.append((phase, folder, traces[phase]))
    generation = ledger(base, logs, identity)
    assert np.array_equal(load(base / "restart1825.npz")["both"], a["rights"])
    old = load(base / "transfer1825.npz")["fresh"]
    assert all(np.array_equal(old[i], a["old" + str(i)]) for i in range(4))
    assert np.array_equal(
        a["rights"][0, 2:], [1 + spec["twin"], 3 + spec["twin"], 6 + spec["twin"]]
    )
    compare = []
    wire = []

    def eq(x, y, tol=1e-7):
        assert np.shape(x) == np.shape(y), (np.shape(x), np.shape(y))
        d = float(np.max(np.abs(x - y) / (1 + np.abs(y))))
        assert d <= tol, (d, tol)
        compare.append(d)

    item, reason = a["rights"][0, 2:4]
    target = p["mark"] + np.array([0.2 * (-1) ** (int(item) + 1), 0.055 * (reason - 4.5)])
    eq(a["goal"][0], target)
    changed = int(p["moved"])
    assert int(a["changed"]) == changed
    gap = np.zeros(2)
    matrix = []
    skills = []
    exposures = []
    sign = []
    labels = ["axis", "rotor", "repair", "future"]
    for key, idx in zip(labels, [0, 1, changed, 2], strict=True):
        phase = "before" if key in AREAS[:2] else "after"
        m = p[phase][idx]
        axis = int(idx == 1)
        options = p["offers"]
        predictions = np.zeros((len(options), 2, 2))
        predictions[:, 0, axis] = 0.25 * options[:, 2]
        predictions[:, 1, axis] = -0.25 * options[:, 2]
        eq(a[key + "Hypotheses"], predictions)
        pick = int(np.argmax(abs(options[:, 2])))
        assert int(a[key + "Probe"]) == pick
        x = np.vstack((options[pick], p["corners"]))
        eq(a[key + "Input"], x)
        eq(a[key + "Proposed"], x[:, :2])
        y = moves(x, m)
        expected = np.sign(m[2, axis])
        resolutions = np.sign(np.round(moves(options, m)[:, axis] / 0.2))
        assert resolutions[pick] == expected
        sign.append(float(np.mean(resolutions == expected)))
        z = motion(W, x)["value"]
        beta = np.linalg.lstsq(
            np.vstack((z, np.sqrt(0.001) * np.eye(6))),
            np.vstack((y - x[:, :2], np.zeros((6, 2)))),
            rcond=None,
        )[0]
        if key == "repair":
            matrix[changed] = beta
        else:
            matrix.append(beta)
        if key == "rotor":
            frozen = list(matrix)
        test = p["tests"]
        est = test[:, :2] + motion(W, test)["value"] @ beta
        reference = moves(test, m)
        recorded = a[
            ("initial" if phase == "before" else ("end" if idx == 2 else "fixed")) + AREAS[idx]
        ]
        eq(est, recorded)
        skills.append(error(est, reference))
        exposures.append(error(test[:, :2], reference))
    for i, name in enumerate(AREAS[:2]):
        x = p["monitor"]
        gap[i] = error(x[:, :2] + motion(W, x)["value"] @ frozen[i], moves(x, p["after"][i]))
        assert np.array_equal(a["fixed" + name], a["end" + name])
        if i != changed:
            assert np.array_equal(a["initial" + name], a["fixed" + name])
    assert np.array_equal(a["initialpulse"], p["tests"][:, :2])
    assert np.array_equal(a["fixedpulse"], a["initialpulse"])
    eq(gap, a["monitorError"])
    assert int(np.argmax(gap)) == changed
    for key in ("open", "link", "run", "detect", "update", "resume", "cold", "further", "last"):
        old_version = traces["open"]["versions"]
        assert all(traces[key]["versions"][k] == old_version[k] for k in ("desk", "drive"))
    for name in ("camera", "code", "focus", "preference", AREAS[1 - changed]):
        assert traces["link"]["versions"][name] == traces["last"]["versions"][name]
    assert traces["run"]["versions"]["science"] != traces["last"]["versions"]["science"]
    assert traces["run"]["versions"][AREAS[changed]] != traces["last"]["versions"][AREAS[changed]]
    assert traces["resume"]["versions"] == traces["cold"]["versions"]
    assert {
        k for k, v in traces["cold"]["versions"].items() if traces["last"]["versions"][k] != v
    } == {"pulse"}

    order = p["order"]
    for phase, key, mats in (("before", "induce", frozen), ("after", "renew", matrix)):
        u = p["orders"]
        eq(a[key + "Input"], u)
        eq(a[key + "Proposed"], u[:, :2])
        actual = unfold(u[:, :2], order, u[:, 2:], lambda i, x, phase=phase: moves(x, p[phase][i]))[
            :, 1
        ]
        candidates = []
        for pair in ((0, 1), (1, 0)):
            result = unfold(
                u[:, :2],
                pair,
                u[:, 2:],
                lambda i, x, mats=mats: x[:, :2] + motion(W, x)["value"] @ mats[i],
            )[:, 1]
            candidates.append(np.mean((result - actual) ** 2))
        eq(a[key + "Loss"], np.array(candidates))
        assert np.array_equal(a[key + "Sequence"], order)
        assert np.argmin(candidates) == order[0]

    scenes = []
    for j, (key, scene) in enumerate(SCENES):
        start = p[scene + "Point"]
        menu = p[scene + "Menu"]
        law = p["after" if j else "before"]
        bank = matrix if j else frozen

        def physical(i, x, law=law):
            return moves(x, law[i])

        def learned(i, x, bank=bank):
            return x[:, :2] + motion(W, x)["value"] @ bank[i]

        real = unfold(start, order, menu, physical)
        native = unfold(start, order, menu, learned)
        intervention = menu[:1].copy()
        intervention[0, :2] *= -1
        alt = unfold(start, order, intervention, learned)[:, 1]
        eq(alt, a[key + "Invert"])
        eq(a[key + "Candidates"], native)
        eq(a[key + "Origin"][0], start)
        eq(a[key + "Goal"][0], target)
        eq(a[key + "Bias"][0], p["bias"])

        def costs(y):
            return np.square(y - target).mean(1)

        utility = costs(real[:, 1])
        forecast = costs(native[:, 1])
        eq(a[key + "Loss"], forecast)
        best = int(forecast.argmin())
        assert best == int(a[key + "Choice"])
        eq(a[key + "Selected"][0], menu[best])
        eq(a[key + "Step"][0], native[best, 0])
        assert np.array_equal(a[key + "Step"], a[key + "Read"])
        packet = a[key + "Result"][0]
        command = execute(packet[:14], p)
        eq(command, menu[best], 1.0e-9)
        wire.append(float(np.max(np.abs(command - menu[best]))))
        actual = unfold(start, order, command[None], physical)[0, 1]
        prediction = packet[14:16]
        eq(prediction, native[best, 1])
        image = packet[16:305]
        eq(image, render(prediction + p["bias"]))
        assert np.array_equal(packet[305:], p[scene + "Background"])
        eq(actual, real[best, 1])
        mistake = error(prediction, actual)
        regret = float(utility[best] - utility.min())
        bad = ["position" if mistake > 0.055 else "", "regret" if regret > 0.01 else ""]
        scenes.append(
            dict(
                name=key,
                index=best,
                ideal=int(utility.argmin()),
                forecast=mistake,
                actual=float(utility[best]),
                minimum=float(utility.min()),
                regret=regret,
                first=float(utility[0]),
                hidden=float(utility.mean()),
                permute=float(utility[(best - 1) % 4]),
                short=float(utility[costs(native[:, 0]).argmin()]),
                pixel=error(image, render(actual + p["bias"])),
                fail=[v for v in bad if v],
            )
        )
    mismatch = ["drive" + str(i) for i, x in enumerate(skills) if x > 0.035]
    mismatch.extend(s["name"] + "." + x for s in scenes for x in s["fail"])
    total = sum(
        (post / f).stat().st_size for f in ("owner.db", "model.npz", "evidence.bin", "active.json")
    )
    return dict(
        name=identity,
        model=spec["model"],
        domain=spec["domain"],
        owner=spec["twin"],
        generation=generation,
        maxerr=max(compare),
        wire=max(wire),
        new=changed,
        skills=skills,
        before=exposures,
        random_sign=sign,
        bytes=total,
        scenes=scenes,
        passed=not mismatch,
        elapsed=sum(sum(t["timers"].values()) for t in traces.values()),
        first_error=mismatch[0] if mismatch else None,
    )


def audit(source):
    items = read(Path("private/spec.json"))
    rows = [check(item, source) for item in items]
    assert len(rows) % 2 == 0
    for i in range(0, len(rows), 2):
        a, b = items[i : i + 2]
        x, y = [load(Path("private") / t["name"] / "private.npz") for t in (a, b)]
        assert x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
        assert a["model"] == b["model"] and a["twin"] == 0 and b["twin"] == 1
        assert digest(source / a["name"] / "model.npz") == digest(source / b["name"] / "model.npz")
    print(json.dumps(dict(rows=rows, passed=all(x["passed"] for x in rows)), allow_nan=False))


if __name__ == "__main__":
    audit(Path(sys.argv[3]))
