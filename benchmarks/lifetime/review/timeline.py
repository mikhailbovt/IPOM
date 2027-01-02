"""Independent temporal ledger. No use of the IPOM reader or its active locator."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from numeric import names

generator = np.random.default_rng(46111303)
vocab = []
for width in [16, 16, 16, 8]:
    d = {}
    for i, alias in enumerate(generator.permutation(width)):
        d[int(alias)] = i // 2
    vocab.append(np.array([d[j] for j in range(width)]))


def decode(data):
    return np.column_stack([a[x] for a, x in zip(vocab, data.T, strict=True)])


def code(q):
    return (int(q[0]) * 8 + int(q[1])) * 8 + int(q[2])


def answers(prefix, blocked, q, day):
    trial = np.zeros((len(q), 5), np.int64)
    bytes_read = 0
    warm = 0
    hot = np.zeros_like(trial)
    for j, query in enumerate(q):
        addr = code(query)
        mode = int(query[3])
        if mode == 3:
            choices = [k for k in prefix if k // 8 == addr // 8 and k not in blocked]
            if len(choices) != 1:
                continue
            addr = choices[0]
            mode = 2
        if addr in blocked or addr not in prefix or mode == 0:
            continue
        ref, when, value, reason, task, valid = prefix[addr][0 if mode == 1 else -1]
        assert valid != 0
        active = max(v[-1][0] for k, v in prefix.items() if k % 32 == addr % 32) == ref
        warm += int(active)
        if not active:
            bytes_read += 36
        if value and (mode == 1 or day < valid):
            trial[j] = [ref, when, value, reason, task]
            if active:
                hot[j] = trial[j]
    return trial, hot, bytes_read, warm


def verify(item):
    name = item["name"]
    folder = Path("passage") / name
    src = Path("public") / name
    with np.load(folder / "model.npz") as f:
        weights = dict(f)
    history = defaultdict(list)
    revoked = set()
    number = 0
    slices = []
    with (folder / "evidence.bin").open("rb") as log:
        for day in item["days"]:
            batch = np.load(src / f"events{day}.npy")
            assert log.read(batch.nbytes) == batch.tobytes()
            tagged = np.load(folder / f"routed{day}.npy")
            canonical = decode(batch[:, :4])
            assert (canonical[:, 3] == 0).all()
            for j in range(0, len(batch), 1024):
                decoded, _ = names(weights, batch[j : j + 1024, :4])
                assert np.array_equal(decoded, canonical[j : j + 1024])
            for group, event, row in zip(tagged, batch, canonical, strict=True):
                k = code(row)
                assert int(group) == k
                number += 1
                if not event[-1]:
                    revoked.add(k)
                history[k].append([number, *map(int, event[4:])])
            assert number == 32 + item["rate"] * day
            q = np.load(src / f"questions{day}.npy")
            labels = decode(q)
            correct, cache, nb, nh = answers(history, revoked, labels, day * item["clock"])
            life = json.loads(Path(f"advance{day}.out").read_bytes())[name]
            cold = json.loads(Path(f"restart{day}.out").read_bytes())[name]
            assert life["count"] == cold["count"] == number and life["gen"] == cold["gen"]
            assert life["active"] == cold["active"] <= 65536 and cold["read"] == number * 36
            assert life["reads"] == cold["reads"] and life["reads"]["both"] == [nb, nh]
            assert life["reads"]["hot"] == [0, nh] and life["reads"]["cold"] == [nb + nh * 36, 0]
            assert nb + nh * 36 <= len(q) * 36
            with (
                np.load(folder / f"advance{day}.npz") as a,
                np.load(folder / f"restart{day}.npz") as b,
            ):
                assert set(a) == set(b)
                for field in a:
                    assert np.array_equal(a[field], b[field]), (name, day, field)
                assert np.array_equal(correct, b["both"]) and np.array_equal(correct, b["cold"])
                assert np.array_equal(cache, b["hot"])
                for off in ("observation", "request"):
                    modified, _ = names(weights, q, off)
                    assert np.array_equal(
                        answers(history, revoked, modified, day * item["clock"])[0], b[off]
                    )
                area = b["index"]
                assert area.size * 8 == life["active"]
                top = np.zeros((3, 512), dtype=np.int64)
                last = np.zeros((7, 32))
                for key, values in history.items():
                    top[:, key] = values[0][0], values[-1][0], int(key in revoked)
                    if last[1, key % 32] < values[-1][0]:
                        last[:, key % 32] = [key, *values[-1]]
                assert np.array_equal(top.ravel(), area[:1536])
                assert np.array_equal(last.ravel(), area[1568:] * (2**24))
                assert np.array_equal(last[1] > 0, area[1536:1568].astype(bool))
                ok = {m: int(np.all(correct == b[m], axis=1).sum()) for m in b if m != "index"}
                slices.append(
                    dict(
                        day=day,
                        positive=int((correct[:, 0] > 0).sum()),
                        probes=len(q),
                        complete=ok,
                        live=life,
                        restart=cold,
                    )
                )
        assert not log.read(1)
    return dict(name=name, slices=slices, passed=ok["hot"] < len(q))
