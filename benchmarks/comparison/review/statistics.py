"""Cross-check raw case logic and every paired integral numerator; no imports from fit/primary."""

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np


def count_extreme(terms):
    distribution = Counter({0: 1})
    for term in map(int, terms):
        nxt = Counter()
        for k, v in distribution.items():
            nxt[k - term] += v
            nxt[k + term] += v
        distribution = nxt
    assert sum(distribution.values()) == 1 << len(terms)
    return sum(freq for t, freq in distribution.items() if abs(t) >= abs(sum(terms)))


def exercises():
    for test in ([0, 0, 0], [1, 0, 1, -1], [1, 3, 7, 22, 3, -9, 5, 1], [-3, 4, 4, 5]):
        expected = sum(
            abs(sum(s * v for s, v in zip(sig, test, strict=True))) >= abs(sum(test))
            for sig in itertools.product([1, -1], repeat=len(test))
        )
        assert expected == count_extreme(test)
    grid = np.zeros((8, 32, 512), np.int16)
    for j in range(32):
        grid[1, j] = 2
        grid[2, j] = -2
        grid[3, j] = (-1) ** j * 2
        grid[4, j, :256] = -2
        grid[4, j, 256:] = 2
        for i in range(512):
            for h in range(2):
                a = int((11 * i + 3 * h + 7 * j) % 29 <= 17)
                b = int((17 * i + 5 * h + 19 * j) % 31 <= 11)
                grid[5, j, i] += a - b
                grid[6, j, i] -= a - b
    return {f"test{i}": (mat, [32, 32]) for i, mat in enumerate(grid)}


def jsonfile(path):
    return json.loads(Path(path).read_bytes())


def observed(exam, train):
    fit = jsonfile(train / "recount.out")
    roster = jsonfile(exam / "recount.out")
    c = jsonfile(exam / "config.json")
    denominators = {}
    for v in fit["rows"]:
        control = fit["controls"][v["group"]]
        assert max(control["analytic"]) <= 0.005
        for m in ("common", "own"):
            scores = v["loss"]
            base, test = scores[m]
            eligible = (
                base <= 0.025
                and 2 * base <= control["empty"][0]
                and test < scores["wrong_" + m][1]
                and test < scores["random_" + m][1]
            )
            assert eligible == v["eligible"][m]
            key = (v["series"], m, v["method"])
            denominators.setdefault(key, {})[v["group"]] = int(eligible)
    assert len(denominators) == 24 and all(
        set(row) == set(range(32)) for row in denominators.values()
    )
    with np.load(exam / "episodes.npz", allow_pickle=False) as table:
        # Recover each of the four task outcomes without using "whole".
        passed = (table["worst"] <= 0.15) & (table["right"] | ~table["critical"])
        passed[:, :, :, 2] &= table["improved"] | ~table["relevant"]
        assert np.array_equal(passed, table["passed"])
        first = np.zeros(passed.shape[:3], dtype=np.int8)
        for j in (3, 2, 1, 0):
            first[~passed[..., j]] = j + 1
        assert np.array_equal(first, table["first_error"])
        ids = table["ids"].tolist()
        sequence = [ids.index(value) for pool in c["worlds"] for value in pool]
        assert len(sequence) == len(set(sequence)) == 512
        assert np.array_equal(table["groups"][sequence], [0] * 256 + [1] * 256)
    counts = np.count_nonzero(first[:, sequence] == 0, axis=-1)
    cells = {}
    for j, d in enumerate(roster["names"]):
        label = (d["series"], d["mode"], d["method"])
        if label in denominators:
            cells.setdefault(label, {})[d["group"]] = counts[j, :]
    result = {}
    for (k, mode, m), row in sorted(cells.items()):
        if m == "ipom":
            continue
        base = (k, mode, "ipom")
        rates = np.stack([cells[base][j] - row[j] for j in range(32)])
        result["/".join((k, mode, m))] = (
            rates,
            [sum(denominators[x].values()) for x in (base, (k, mode, m))],
        )
    assert len(result) == 20
    return result


def permutations(grid):
    n = len(grid)
    matrix = np.stack([x[0] for x in grid.values()]).reshape(-1, 512).astype("float64")
    a, b, c = [np.random.default_rng(j) for j in [14255001, 14255002, 14255003]]
    paths = np.load("indices.npy", allow_pickle=False, mmap_mode="r")
    expected = np.load("numerators.npy", allow_pickle=False)
    assert paths.shape == (2**16, 544) and expected.shape == (2**16, n)
    ids = list(grid)
    keys = list(jsonfile("primary.json"))
    perm = [keys.index(k) for k in ids]
    assert len(set(perm)) == n
    results = np.empty((65536, n), np.int64)
    for j in range(0, 65536, 256):
        fitted = a.integers(32, size=8192).reshape(256, 32)
        lhs = b.integers(256, size=65536).reshape(256, 256)
        rhs = c.integers(256, size=65536).reshape(256, 256)
        assert np.array_equal(np.column_stack((fitted, lhs, rhs)), paths[j : j + 256])
        indices = np.concatenate((lhs, 256 + rhs), axis=1)
        banks = np.zeros((256, 512), np.float64)
        np.add.at(banks, (np.arange(256)[:, None], indices), 1)
        by_seed = (banks @ matrix.T).reshape(256, n, 32)
        tot = np.take_along_axis(by_seed, fitted[:, None, :], axis=2).sum(2)
        assert np.array_equal(tot, expected[j : j + 256, perm])
        results[j : j + 256] = tot
    return results


def check(args):
    grid = observed(*map(Path, args)) if args else exercises()
    values = permutations(grid)
    recorded = jsonfile("primary.json")
    assert set(recorded) == set(grid)
    verified = {}
    for i, (key, (delta, ok)) in enumerate(grid.items()):
        distribution = sorted(map(int, values[:, i]))
        low = distribution[81]
        high = distribution[65454]
        signs = count_extreme([int(row.sum()) for row in delta])
        first = int(delta[:, :256].sum())
        second = int(delta[:, 256:].sum())
        direction = 0
        if ok == [32, 32] and signs / (1 << 32) <= 0.0025 and first * second > 0:
            if high / 32768 < -0.05 and second < 0:
                direction = -1
            if low / 32768 > 0.05 and first > 0:
                direction = 1
        row = dict(
            total=first + second,
            families=[first, second],
            control=ok,
            interval=[low, high],
            extreme=signs,
            direction=direction,
        )
        assert row == recorded[key], (key, row, recorded[key])
        verified[key] = row
    if not args:
        assert [row["direction"] for row in verified.values()][:5] == [0, 1, -1, 0, 0]
        assert np.array_equal(values[:, 5], -values[:, 6])
        assert (values[:, [0, 4, 7]] == 0).all()
        assert (values[:, 1] == 32768).all() and (values[:, 2] == -32768).all()
        assert verified["test1"]["extreme"] == verified["test2"]["extreme"] == 2
        assert verified["test3"]["extreme"] == 1 << 32
    print(json.dumps(dict(contrasts=verified, draws=65536 * 544, numerators=values.size)))


if __name__ == "__main__":
    check(sys.argv[2:])
