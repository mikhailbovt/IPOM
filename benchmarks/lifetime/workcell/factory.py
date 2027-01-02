"""Physical supplier for development and post-issuance measurements. NumPy only."""

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np

AREAS = ("axis", "rotor", "pulse")
assert "ipom" not in sys.modules


def vectors(point, M):
    x, y, u, v = point.T
    return point[:, :2] + np.column_stack((x, y, u, v, x * u, y * v)) @ M


def listed(actions, link, offset):
    codes = actions @ link + offset
    rows = []
    for regs in codes:
        words = []
        for index, num in enumerate(regs):
            words.extend((13, index, num))
        rows.append([*words, 27, 4])
    return np.array(rows)


def scene(rng):
    base = rng.uniform(-0.36, 0.36, 2)
    bg = rng.uniform(-1, 1, 17 * 17)
    choices = rng.uniform(-0.76, 0.76, (4, 4))
    return base, bg, choices


def strips(x):
    n = 4 * x + 8
    k = np.floor(n).astype(int)
    assert np.all((k >= 0) & (k < 16))
    profile = np.zeros((2, 17))
    profile[[0, 1], k] = k + 1 - n
    profile[[0, 1], k + 1] = n - k
    return profile.ravel()


def common(rng):
    r = np.eye(4)
    bias = rng.uniform(-0.11, 0.11, 2)
    bus = np.linalg.qr(rng.normal(size=(4, 4)))[0] * rng.uniform(0.68, 1.18, 4)
    p = np.r_[r, -np.ones((1, 4)), np.zeros((1, 4))] * 0.6
    pairs = np.vstack((p, p @ np.linalg.qr(rng.normal(size=(4, 4)))[0] + 0.035))
    offers = np.zeros((5, 4))
    offers[:, 2] = rng.permutation([0.0, 0.045, 0.165, 0.41, 0.79])
    corners = np.array(
        list(itertools.product((-0.52, 0.52), (-0.52, 0.52), (-0.73, 0.73), (-0.73, 0.73)))
    )
    rng.shuffle(corners)
    orders = np.array([[0.09, -0.11, 0.74, 0.0, 0.0, 0.0], [-0.17, 0.11, 0.0, 0.0, 0.72, 0.0]])
    data = dict(
        pairs=pairs,
        bias=bias,
        bus=bus,
        offset=rng.uniform(-0.37, 0.37, 4),
        offers=offers,
        corners=corners,
        orders=orders,
        monitor=np.array([[0.0, 0.0, 0.71, 0.0]]),
        tests=rng.uniform(-0.64, 0.64, (32, 4)),
        mark=rng.uniform(-0.16, 0.16, 2),
    )
    for prefix in ("sceneA", "sceneB", "sceneC", "sceneD"):
        value, bg, controls = scene(rng)
        data.update(
            {
                prefix + "Point": value,
                prefix + "Background": bg,
                prefix + "Menu": controls,
                prefix + "Lines": strips(value + bias),
            }
        )
    return data


def development(info):
    rng = np.random.default_rng([55871, info["pair"]])
    p = common(rng)
    mat = rng.uniform(-0.11, 0.11, (3, 6, 2))
    for m, j in zip(mat, (0, 1, 0), strict=True):
        m[2, 1 - j] *= 0.30
        m[2, j] = rng.choice([-1, 1]) * rng.uniform(0.23, 0.32)
        m[3, 1 - j] = rng.choice([-1, 1]) * rng.uniform(0.12, 0.19)
        m[4:] *= 1.2
    moved = mat.copy()
    changed = info["domain"]
    moved[changed, 2] *= -1
    p.update(
        before=mat, after=moved, order=np.array([changed, 1 - changed]), moved=np.array(changed)
    )
    return p


def sensor(info, p, previous, replies):
    output = {}
    source = p["before"] if previous in ("open", "link") else p["after"]

    def inspect(name, entry, argument):
        assert np.array_equal(replies[name + "Input"], argument)
        output[name + "Outcome"] = entry

    def lesson(key, idx):
        rows = replies[key + "Input"]
        assert rows.shape == (17, 4) and any(np.array_equal(rows[0], o) for o in p["offers"])
        assert np.array_equal(rows[1:], p["corners"])
        assert np.array_equal(rows[:, :2], replies[key + "Proposed"])
        output[key + "Outcome"] = vectors(rows, source[idx])

    if previous == "open":
        inspect("sensor", p["bias"][None], np.zeros((1, 1)))
        inspect("bridge", listed(p["pairs"], p["bus"], p["offset"]), p["pairs"])
        for index, area in enumerate(AREAS[:2]):
            lesson(area, index)
    elif previous in ("link", "update"):
        key = "induce" if previous == "link" else "renew"
        x = p["orders"]
        i, j = p["order"]
        first = vectors(x[:, :4], source[i])
        finish = vectors(np.column_stack((first, x[:, 4:])), source[j])
        inspect(key, finish, x)
    elif previous == "run":
        for index, area in enumerate(AREAS[:2]):
            key = "monitor" + area
            inspect(key, vectors(p["monitor"], source[index]), p["monitor"])
            output[key + "Proposed"] = replies[key + "Proposed"]
    elif previous == "detect":
        which = replies["changed"]
        assert which.shape == () and which.item() in (0, 1)
        lesson("repair", int(which))
        output["changed"] = which
    elif previous == "cold":
        lesson("future", 2)
    elif previous:
        assert previous in ("resume", "further")
    return output


def request(current, p, prior):
    allowed = {
        "open": "mark pairs offers corners",
        "link": "orders tests",
        "run": "monitor sceneA",
        "detect": "offers corners",
        "update": "orders tests",
        "resume": "sceneA sceneB",
        "cold": "sceneC offers corners",
        "further": "",
        "last": "tests sceneD",
    }
    given = dict(prior)
    for key in allowed[current].split():
        slots = (
            [key + suffix for suffix in ("Lines", "Background", "Menu")]
            if key.startswith("scene")
            else [key]
        )
        for k in slots:
            assert k not in given
            given[k] = p[k]
    return given


def run(generate, source, previous, current):
    items = json.loads(Path("spec.json").read_bytes())
    for item in items:
        path = Path(item["name"])
        if current == "open":
            path.mkdir()
            with (path / "private.npz").open("xb") as f:
                np.savez(f, **generate(item))
        with np.load(path / "private.npz", allow_pickle=False) as f:
            p = dict(f)
        out = {}
        if previous in ("open", "link", "run", "detect", "update", "cold"):
            with np.load(
                Path(source) / item["name"] / (previous + "Out.npz"), allow_pickle=False
            ) as f:
                out = dict(f)
        received = sensor(item, p, previous, out)
        with (path / (current + "In.npz")).open("xb") as f:
            np.savez(f, **request(current, p, received))


if __name__ == "__main__":
    run(development, *sys.argv[2:])
