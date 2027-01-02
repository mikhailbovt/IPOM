"""Fixed paired two-factor analysis. No predictor or labels are learned here."""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np

RIVALS = ("mono", "transformer", "moe_total", "moe_active", "ssm")
B = 65536
DEN = 32768


def read(path):
    return json.loads(path.read_bytes())


def sign_flips(sums):
    """Exact two-sided count, including ties, with integral half-sums."""

    def expand(terms):
        z = np.array([0], dtype=np.int64)
        for t in terms:
            z = np.concatenate([z - int(t), z + int(t)])
        return z

    cut = len(sums) // 2
    v = expand(sums[:cut])
    w = np.sort(expand(sums[cut:]))
    t = abs(int(sum(sums)))
    if t == 0:
        return int(v.size * w.size)
    lower = np.searchsorted(w, -t - v, side="right")
    upper = np.searchsorted(w, t - v, side="left")
    return int(np.sum(lower + w.size - upper))


def smoke():
    # Two nulls, two opposite shifts, both heterogeneous effects and ties.
    s, w, q = np.indices((32, 512, 2))
    one = np.ones_like(q)
    z = np.zeros_like(q)
    a = (((s * 7 + w * 11 + q * 3) % 29) < 18).astype(int)
    b = (((s * 19 + w * 17 + q * 5) % 31) < 12).astype(int)
    effects = [
        z,
        one,
        -one,
        np.where(s % 2, -one, one),
        np.where(w < 256, -one, one),
        a - b,
        b - a,
        2 * q - 1,
    ]
    return np.stack([t.sum(2) for t in effects]), ["test" + str(i) for i in range(len(effects))], {}


def paired(test, fit):
    exam = read(test / "receipt.json")["result"]
    rows = read(fit / "receipt.json")["result"]
    assert rows["analytic"] and exam["checked"] == 1284
    names = exam["names"]
    with np.load(test / "episodes.npz", allow_pickle=False) as data:
        g, ids = data["groups"], data["ids"]
        complete = data["whole"]
        assert complete.shape == (1284, 512, 2) and complete.dtype == bool
        assert np.array_equal(complete, data["first_error"] == 0)
        assert np.array_equal(complete, data["passed"].all(3))
        order = np.argsort(ids)
        family = np.repeat([0, 1], 256)
        assert np.array_equal(g[order], family)
        expected = np.r_[310000003 + 19001 * np.arange(256), 320000009 + 21001 * np.arange(256)]
        assert np.array_equal(ids[order], expected)
    assert len({(r["series"], r["group"], r["method"], r["mode"]) for r in names}) == 1284

    def find(method):
        pairs = sorted(
            (d["group"], i)
            for i, d in enumerate(names)
            if (d["series"], d["method"], d["mode"]) == (budget, method, mode)
        )
        assert [x[0] for x in pairs] == list(range(32))
        passes = [
            r["eligible"][mode]
            for r in rows["rows"]
            if r["series"] == budget and r["method"] == method
        ]
        assert len(passes) == 32
        return complete[[i for _, i in pairs]][:, order].sum(2), sum(passes)

    differences = []
    labels = []
    evidence = {}
    for budget in ("size", "work"):
        for mode in ("own", "common"):
            root, nr = find("ipom")
            for rival in RIVALS:
                other, nc = find(rival)
                key = "/".join((budget, mode, rival))
                differences.append(root - other)
                labels.append(key)
                evidence[key] = [nr, nc]
    return np.stack(differences), labels, evidence


def resample(x):
    assert x.shape[1:] == (32, 512) and np.max(np.abs(x)) <= 2
    matrix = x.transpose(1, 0, 2).reshape(32, -1).astype(np.float64)
    gen = [np.random.Generator(np.random.PCG64(14255001 + i)) for i in range(3)]
    draws = np.empty((B, 544), dtype=np.uint16)
    result = np.empty((B, len(x)), dtype=np.int32)
    n = 128
    for start in range(0, B, n):
        multiplicity = []
        for j, (size, offset) in enumerate(((32, 0), (256, 32), (256, 288))):
            ids = gen[j].integers(0, size, (n, size), dtype=np.int64)
            draws[start : start + n, offset : offset + size] = ids
            slots = ids + np.arange(n)[:, None] * size
            counts = np.bincount(slots.ravel(), minlength=n * size).reshape(n, size)
            multiplicity.append(counts.astype(np.float64))
        u, v, w = multiplicity
        inner = (u @ matrix).reshape(n, len(x), 512)
        raw = (inner @ np.hstack((v, w))[:, :, None])[:, :, 0]
        assert (raw == np.round(raw)).all() and np.max(np.abs(raw)) <= DEN
        result[start : start + n] = raw.astype(np.int32)
    np.save("indices.npy", draws, allow_pickle=False)
    np.save("numerators.npy", result, allow_pickle=False)
    return result


def run(args):
    assert sign_flips([1, 1, 1, 1]) == 2 and sign_flips([0] * 32) == 2**32
    x, labels, controls = paired(*map(Path, args)) if args else smoke()
    sample = resample(x)
    ix = [(B - 1) // 800, (B - 1) - ((B - 1) // 800)]
    ordered = np.sort(sample, axis=0)
    results = {}
    for j, key in enumerate(labels):
        effect = x[j]
        a, b = map(int, ordered[ix, j])
        p = sign_flips(effect.sum(1))
        families = [int(d.sum()) for d in np.split(effect, 2, axis=1)]
        matches = controls.get(key, [32, 32])
        allowed = min(matches) == 32 and p * 400 <= 2**32
        better = a * 20 > DEN and min(families) > 0
        worse = b * 20 < -DEN and max(families) < 0
        finding = int(allowed) * (int(better) - int(worse))
        results[key] = dict(
            total=int(effect.sum()),
            families=families,
            control=matches,
            interval=[a, b],
            extreme=p,
            direction=finding,
        )
    Path("primary.json").write_text(json.dumps(results, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    run(sys.argv[2:])
