# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Independent reconstruction of exposed- and concealed-consequence controls."""

import json
import sys
from pathlib import Path

sys.path[:0] = sys.argv[1:3]
import numpy as np
from numeric import motion

assert "torch" not in sys.modules and "ipom" not in sys.modules
STEPS = ["firstCycle", "secondCycle", "interrupt", "novel", "later"]


def arr(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def linear(X):
    return np.column_stack((X, X[:, 0] * X[:, 2], X[:, 1] * X[:, 3]))


def calc(x, y):
    return float(np.sqrt(np.mean(np.square(x - y))))


def same(x, y, tol=1.0e-7):
    assert x.shape == y.shape and np.max(np.abs(x - y) / (1 + np.abs(y))) <= tol


def compare(root, nominal):
    name = nominal["name"]
    pre = root / "train" / name
    post = root / "cold" / name
    recorded = arr(Path("replays") / (name + ".npz"))
    weights = arr(post / "model.npz")
    stripped = {**weights, "drive.weights.common": np.zeros_like(weights["drive.weights.common"])}
    p = arr(root / "private" / name / "private.npz")
    opening = arr(pre / "openOut.npz")
    first = arr(pre / "runOut.npz")
    revised = arr(pre / "resumeOut.npz")
    later = arr(post / "coldOut.npz")
    final = arr(post / "lastOut.npz")
    order = p["order"]
    sample = {}
    lessons = []
    truth = []
    # Reconstruct four distinct personal parameter revisions from actual measurements.
    for area, cls, source, sink, i in (
        ("axis", "before", opening, pre / "linkIn.npz", 0),
        ("rotor", "before", opening, pre / "linkIn.npz", 1),
        ("repair", "after", arr(pre / "detectOut.npz"), pre / "updateIn.npz", int(p["moved"])),
        ("future", "after", later, post / "furtherIn.npz", 2),
    ):
        inp = source[area + "Input"]
        value = arr(sink)[area + "Outcome"]
        assert len(inp) == 17 and len(set(map(tuple, inp))) == 17
        assert set(map(tuple, inp)).isdisjoint(map(tuple, p["tests"]))
        effect = value - inp[:, :2]
        same(effect, linear(inp) @ p[cls][i])
        features = motion(weights, inp)["value"]
        fit = np.linalg.solve(features.T @ features + 0.001 * np.eye(6), features.T @ effect)
        exact = np.linalg.lstsq(linear(inp), effect, rcond=None)[0]
        same(exact, p[cls][i])
        sample[area] = (inp, effect, fit, exact)
        evaluation = p["tests"]
        real = linear(evaluation) @ p[cls][i]
        est = motion(weights, evaluation)["value"] @ fit
        stored = effect[((evaluation[:, None] - inp) ** 2).sum(2).argmin(1)]
        lessons.append(
            dict(
                role=area,
                learnt=calc(est, real),
                hold=calc(real, 0.0),
                nearest=calc(stored, real),
                analytic=calc(linear(evaluation) @ exact, real),
            )
        )
        truth.extend(inp.tolist())

    endpoint = opening["rights"][0]
    trim = np.array([0.2 if endpoint[2] % 2 else -0.2, (endpoint[3] - 4.5) * 0.055])
    original = p["mark"] + trim
    twin = p["mark"] + np.array([-trim[0], (-0.5 if nominal["twin"] == 0 else -1.5) * 0.055])
    basis = ["axis", "rotor"]
    updated = basis.copy()
    updated[int(p["moved"])] = "repair"
    results = []
    for j, (key, letter, record) in enumerate(
        zip(STEPS, "AABCD", [first, revised, revised, later, final], strict=True)
    ):
        phase = "after" if j else "before"
        matrix = p[phase]
        start = p["scene" + letter + "Point"]
        actions = p["scene" + letter + "Menu"]
        model = updated if j else basis
        assert set(map(tuple, p["pairs"])).isdisjoint(map(tuple, actions))
        assert len(np.unique(actions, axis=0)) == 4
        projection = p["scene" + letter + "Lines"].reshape(2, 17)
        eq = projection @ np.linspace(-2, 2, 17)
        same(eq, start + p["bias"])
        same(original, record[key + "Goal"][0])

        def cascade(initial, opts, mode, model=model, matrix=matrix):
            x = np.tile(initial, (len(opts), 1))
            trace = []
            for axis, cmd in zip(
                order[::-1] if mode == "reverse" else order, np.split(opts, 2, axis=1), strict=True
            ):
                X = np.concatenate([x, cmd], 1)
                assert set(map(tuple, X)).isdisjoint(map(tuple, truth))
                probe, delta, beta, law = sample[(basis if mode == "stale" else model)[axis]]
                if mode == "machine":
                    step = linear(X) @ matrix[axis]
                elif mode == "analytic":
                    step = linear(X) @ law
                elif mode == "frozen":
                    step = 0.0
                elif mode == "nearest":
                    step = delta[((X[:, None] - probe) ** 2).mean(-1).argmin(1)]
                else:
                    if mode == "reason":
                        X[:, 2:] *= -1
                    elif mode == "common":
                        X[:, :2] *= -1
                    feat = motion(
                        stripped if mode == "cut" else weights,
                        X,
                        "request" if mode == "request" else "",
                    )["value"]
                    step = feat @ beta
                x = x + step
                trace.append(x)
            return np.stack(trace, axis=1)

        actual = cascade(start, actions, "machine")

        def cost(x, aim=original):
            return np.mean((x - aim) ** 2, axis=-1)

        losses = cost(actual[:, 1])
        changes = {}
        for mode in (
            "real",
            "cut",
            "common",
            "reason",
            "request",
            "stale",
            "reverse",
            "nearest",
            "frozen",
            "cameraOff",
            "analytic",
        ):
            coords = eq if mode == "cameraOff" else start
            new = cascade(coords, actions, mode)
            scores = cost(new[:, 1])
            idx = int(np.argmin(scores))
            if mode not in ("cameraOff", "analytic"):
                saved = recorded[key + mode]
                same(saved, new)
                assert idx == int(recorded[key + mode + "Index"])
            if mode == "real":
                base = new
                winner = idx
                same(base, record[key + "Candidates"])
                assert winner == int(record[key + "Choice"])
            if mode == "analytic":
                same(actual, new)
            changes[mode] = dict(
                index=idx, cost=float(losses[idx]), error=calc(new[:, 1], actual[:, 1])
            )

        def variant(label, scores, changes=changes, losses=losses):
            k = int(scores.argmin())
            changes[label] = dict(index=k, cost=float(losses[k]))

        minimum = losses.min()
        predictions = cost(base[:, 1])
        variant("first", np.zeros(4))
        variant("shuffle", np.roll(predictions, 1))
        variant("short", cost(base[:, 0]))
        variant("dropE", cost(base[:, 1], p["mark"]))
        variant("dropH", cost(base[:, 1], trim))
        variant("other", cost(base[:, 1], twin))
        costs = predictions.copy()
        costs[0] = cost(record[key + "Invert"])[0]
        variant("inverted", costs)
        inverted = actions.copy()
        inverted[0, :2] *= -1
        same(record[key + "Invert"], cascade(start, inverted, "real")[0:1, 1])
        # The changed option can affect the index, never actual unmodified forecasts.
        assert np.array_equal(costs[1:], predictions[1:])
        target = actions[winner]
        f = (later if j == 2 else record)[key + "Result"][0]
        volts = f[2:12:3]
        decoded = (volts - p["offset"]) @ np.linalg.inv(p["bus"])
        same(decoded, target, 1.0e-9)
        blind = -p["offset"] @ np.linalg.inv(p["bus"])
        assert np.linalg.norm(decoded - blind) > 1.0e-6
        assert np.array_equal(f[305:], p["scene" + letter + "Background"])
        damaged = f[305:].copy()
        damaged[0] = np.nextafter(damaged[0], np.inf)
        assert not np.array_equal(f[305:], damaged)
        header = record[key + "Step"][0]
        assert np.array_equal(header, (later if j == 2 else record)[key + "Read"][0])
        results.append(
            dict(
                key=key,
                methods=changes,
                unknown=float(losses.mean()),
                minimum=float(minimum),
                wire=float(np.linalg.norm(decoded - blind)),
                physical=np.array(losses).tolist(),
                predicted=predictions.tolist(),
            )
        )
    changed = int(p["moved"])
    corrected = calc(revised["secondCycleCandidates"], first["firstCycleCandidates"])
    assert corrected > 0.0
    return dict(
        name=name,
        model=nominal["model"],
        domain=nominal["domain"],
        twin=nominal["twin"],
        lessons=lessons,
        scenes=results,
        updated=changed,
        corrected=corrected,
        code_changed=not np.array_equal(
            first["firstCycleResult"][0, :14], revised["secondCycleResult"][0, :14]
        ),
        image_changed=not np.array_equal(
            first["firstCycleResult"][0, 16:305], revised["secondCycleResult"][0, 16:305]
        ),
    )


def assess(path):
    items = json.loads((path / "private" / "spec.json").read_bytes())
    variants = [compare(path, s) for s in items]
    for a, b in zip(variants[::2], variants[1::2], strict=True):
        assert (
            a["model"] == b["model"]
            and a["domain"] == b["domain"]
            and (a["twin"], b["twin"]) == (0, 1)
        )
        for x, y in zip(a["scenes"], b["scenes"], strict=True):
            assert x["methods"]["other"]["index"] == y["methods"]["real"]["index"]
            assert y["methods"]["other"]["index"] == x["methods"]["real"]["index"]
    print(json.dumps(variants, allow_nan=False))


if __name__ == "__main__":
    assess(Path(sys.argv[3]))
