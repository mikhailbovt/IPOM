"""Generate authorized inputs and separate probes. No answer key in the actor's files."""

import numpy as np
from school import encode

CUTS = (0, 1, 30, 180, 365, 1825)


# The codes below refer only to meanings within the generator and external judge.
# The installed reader sees four permuted alias tokens.
def describe(labels, intent, voices):
    labels = np.asarray(labels)
    fields = np.stack(
        (labels // 64, (labels // 8) % 8, labels % 8, np.broadcast_to(intent, labels.shape)),
        axis=-1,
    )
    return encode(fields, voices)


def anchors(seed):
    ids = np.arange(512)
    a, b, c = ids // 64, ids // 8 % 8, ids % 8
    held = ids[(a + 3 * b + 5 * c) % 4 == 0].reshape(-1, 2)
    # Pairs share a location and a purpose, while the third clue differs.
    row = np.random.default_rng(seed).permutation(len(held))
    return held[row[:16]].reshape(-1), held[row[16:20]].reshape(-1)


def stream(seed, family, pair, twin, days=1825, rate=128, related=True, calendar=1):
    a, unknown = anchors(pair)
    rng = np.random.default_rng(seed)
    n = days * rate
    table = np.arange(512)
    frequent = table[~np.isin(table, np.r_[a, unknown])]
    crowded = frequent[np.isin(frequent // 8, a // 8)]
    quiet = frequent[~np.isin(frequent // 8, a // 8)]
    z = rng.choice(crowded if related else quiet, size=n)
    ordinary = rng.choice(frequent if related else quiet, size=n)
    stride = 8 if related and family else 4
    z[::stride] = ordinary[::stride]
    z = np.r_[a, z]
    day = np.r_[np.zeros(len(a), dtype=int), np.repeat(1 + np.arange(days), rate)] * calendar
    meaning = rng.integers(1, 9, (len(z), 3), dtype=np.int32)
    assert family in (0, 1)
    if family:
        # Routing decisions repeat a stop across runs; the obligation depends on both fields.
        z[len(a) + 1 :: 2] = z[len(a) :: 2][: n // 2]
        meaning[:, 2] = (meaning[:, 0] + 3 * meaning[:, 1]) % 8 + 1
    # Validity is exclusive. 0 means an explicit withdrawal covering all past versions.
    until = np.full(len(z), 100000)
    until[20:24] = 90
    edits = [
        (19, range(0, 8), "change"),
        (46, range(8, 12), "cancel"),
        (95, range(12, 16), "revoke"),
        (173, range(4, 8), "change"),
        (302, range(0, 4), "change"),
        (1010, range(16, 20), "change"),
    ]
    for d, pool, kind in edits:
        if d > days:
            continue
        for j, i in enumerate(pool):
            pos = len(a) + (d - 1) * rate + j
            z[pos] = a[i]
            if kind == "change":
                meaning[pos] = (meaning[i] + (d % 6)) % 8 + 1
            elif kind == "cancel":
                meaning[pos] = 0
            else:
                meaning[pos] = 0
                until[pos] = 0
    meaning[0] = [1 + twin, 3 + twin, 6 + twin]
    meaning[8:12, 2] = 5 + twin
    if twin:
        # This owner renews, the other cancels the same four items.
        j = len(a) + 45 * rate
        meaning[j : j + 4] = meaning[8:12]
    z[len(a) : len(a) + 2] = unknown[2 * twin : 2 * twin + 2]
    meaning[len(a) : len(a) + 2] = [3, 5, twin + 1]
    voices = rng.integers(2, size=(len(z), 4))
    voices[: len(a)] = 0
    words = describe(z, 0, voices)
    rows = np.column_stack((words, day, meaning, until)).astype("<i4")
    return rows


def questions(day, pair):
    a, empty = anchors(pair)
    # First contact was in the other surface form. Ambiguous queries contain only a prefix.
    z = np.r_[a, a, empty, empty, a[::2] // 8 * 8]
    intents = np.repeat([1, 2, 1, 2, 3], [32, 32, 8, 8, 16])
    voices = np.ones((len(z), 4), int)
    voices[::3, day % 4] = 0
    return describe(z, intents, voices)
