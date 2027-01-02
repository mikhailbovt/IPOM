"""Induce a small concatenative transducer. No strings or evaluator imports."""

from time import perf_counter

import torch

EOS = 7
MODES = ("compose", "phrase", "swap", "reverse", "once", "mute")
HEAD, JOIN, REPEAT, LITERAL = 1, 2, 3, 4


def check(ok):
    if not ok:
        raise ValueError("outside finite transducer contract")


def unpack(x, width, limit, eos=False):
    check(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and x.shape[1] == width
        and len(x) > 0
        and x.device.type == "cpu"
        and x.dtype == torch.long
    )
    tokens = []
    for row in x.tolist():
        end = row.index(0) if 0 in row else width
        check(end > 0 and not any(row[end:]))
        if eos:
            check(end >= 2 and row[end - 1] == EOS)
            end -= 1
        check(all(1 <= v <= limit for v in row[:end]))
        tokens.append(tuple(row[:end]))
    return tokens


def assign(table, key, value):
    if key in table:
        check(table[key] == value)
    table[key] = value


def divide(command, joins):
    at = [i for i, x in enumerate(command) if x in joins]
    if not at:
        return command, None, ()
    check(len(at) == 1 and 0 < at[0] < len(command) - 1)
    i = at[0]
    return command[:i], command[i], command[i + 1 :]


def align(inputs, outputs):
    # An initial symbol can also start the second segment. Infer boundaries.
    heads = {x[0] for x in inputs}
    joins = {x[i - 1] for x in inputs for i in range(1, len(x)) if x[i] in heads}
    check(joins and heads.isdisjoint(joins))
    visible = {}
    pairs = []
    for command, y in zip(inputs, outputs, strict=True):
        a, j, b = divide(command, joins)
        if j is None:
            assign(visible, a, y)
        else:
            check(b[0] in heads and a[0] in heads)
            pairs.append((a, j, b, y))
    order = {}
    for a, j, b, y in pairs:
        if a in visible and b in visible:
            left = visible[a] + visible[b]
            right = visible[b] + visible[a]
            check(y in (left, right))
            if left != right:
                assign(order, j, 1 if y == left else -1)
    check(order.keys() == joins)
    missing = True
    while missing:
        before = len(visible)
        for a, j, b, y in pairs:
            if order[j] < 0:
                a, b = b, a
            if a in visible:
                k = len(visible[a])
                check(k < len(y) and y[:k] == visible[a])
                assign(visible, b, y[k:])
            if b in visible:
                k = len(visible[b])
                check(k < len(y) and y[-k:] == visible[b])
                assign(visible, a, y[:-k])
        missing = len(visible) > before
    check(all(a in visible and b in visible for a, j, b, y in pairs))
    return heads, order, visible


def motifs(heads, segments):
    # The number of copies is inferred; no names, direction or repeat counts.
    repeat = {}
    for token in {x[-1] for x in segments if len(x) > 1}:
        pairs = [
            (segments[x[:-1]], y)
            for x, y in segments.items()
            if len(x) > 1 and x[-1] == token and x[:-1] in segments
        ]
        if len(pairs) < 2:
            continue
        scales = {len(y) // len(a) for a, y in pairs}
        if len(scales) == 1 and max(scales) > 1 and all(y == a * max(scales) for a, y in pairs):
            repeat[token] = max(scales)
    heads_out = {t: segments.get((t,), ()) for t in heads}
    check(all(len(y) <= 1 for y in heads_out.values()))
    patterns = {}
    for x, y in segments.items():
        if heads_out[x[0]] and x[-1] not in repeat:
            variable = heads_out[x[0]][0]
            code = tuple(-1 if t == variable else t for t in y)
            assign(patterns, x[1:], code)
    for x, y in segments.items():
        count = repeat.get(x[-1], 1)
        key = x[1:-1] if count > 1 else x[1:]
        own = heads_out[x[0]]
        check(key in patterns)
        out = sum((own if t == -1 else (t,) for t in patterns[key]), ())
        check(out * count == y)
    return heads_out, repeat, patterns


def compile_table(api, heads, order, repeat, patterns):
    words = {k: (HEAD, v[0] if v else 0) for k, v in heads.items()}
    for k, v in order.items():
        assign(words, k, (JOIN, v))
    for k, v in repeat.items():
        assign(words, k, (REPEAT, v))
    for key in patterns:
        for k in key:
            assign(words, k, (LITERAL, k))
    check(set(words) == set(range(1, 14)))
    cells = [words[i] for i in range(1, 14)]
    for key, body in sorted(patterns.items()):
        check(len(key) <= 2 and 1 <= len(body) <= 12)
        cells.append((len(key), len(body), *key, *([0] * (2 - len(key))), *body))
    memory = api.KeyMemory.empty(len(cells), 16, writes=len(cells), dtype=torch.float32)
    for i, row in enumerate(cells):
        value = torch.tensor((*row, *([0] * (16 - len(row)))), dtype=torch.float32)
        memory = memory.update(i, value / 16)
    check(memory.remaining == 0 and memory.present.all())
    return dict(matrix=memory.matrix, present=memory.present)


def restore(api, snapshot):
    check(snapshot.keys() == {"matrix", "present"})
    m = snapshot["matrix"]
    check(m.dtype == torch.float32 and m.ndim == 2 and m.shape[0] == 16 and 13 < m.size(1) <= 64)
    mem = api.KeyMemory(m, snapshot["present"], 0)
    raw = mem.read(torch.arange(m.size(1))) * 16
    check(torch.equal(raw, raw.round()))
    cells = [tuple(row) for row in raw.long().tolist()]
    kinds = {k: {} for k in (HEAD, JOIN, REPEAT, LITERAL)}
    for i, row in enumerate(cells[:13], 1):
        tag, data = row[:2]
        check(tag in kinds and not any(row[2:]))
        check(
            {
                HEAD: 0 <= data <= 6,
                JOIN: abs(data) == 1,
                REPEAT: 2 <= data <= 16,
                LITERAL: data == i,
            }[tag]
        )
        kinds[tag][i] = data
    check(all(kinds.values()))
    patterns = {}
    for row in cells[13:]:
        nk, nb = row[:2]
        check(
            0 <= nk <= 2 and 1 <= nb <= 12 and not any(row[2 + nk : 4]) and not any(row[4 + nb :])
        )
        key = row[2 : 2 + nk]
        body = row[4 : 4 + nb]
        check(
            key not in patterns
            and all(t in kinds[LITERAL] for t in key)
            and all(t == -1 or 1 <= t <= 6 for t in body)
        )
        patterns[key] = body
    return kinds[HEAD], kinds[JOIN], kinds[REPEAT], patterns


def decode(tables, mode, chunks, x):
    heads, joins, repeat, patterns = tables
    if mode == "mute":
        return ()
    a, j, b = divide(x, joins)

    def phrase(seq):
        if mode == "phrase":
            return chunks.get(seq, ())
        n = repeat.get(seq[-1], 1)
        suffix = seq[1:-1] if n > 1 else seq[1:]
        if seq[0] not in heads or suffix not in patterns:
            return ()
        h = heads[seq[0]]
        if mode == "swap" and h:
            values = sorted(v for v in heads.values() if v)
            h = values[(values.index(h) + 1) % len(values)]
        block = tuple(h if t == -1 else t for t in patterns[suffix] if t != -1 or h)
        return block * (1 if mode == "once" else n)

    left = phrase(a)
    if j is None:
        return left
    right = phrase(b)
    if not left or not right:
        return ()
    return left + right if (joins[j] > 0) != (mode == "reverse") else right + left


def pack(rows):
    check(all(len(row) <= 48 for row in rows))
    return torch.tensor(
        [list(row) + [EOS] + [0] * (48 - len(row)) for row in rows], dtype=torch.int8
    )


def fit(api, inputs):
    check(inputs.keys() == {"commands", "examples"})
    tic = perf_counter()
    x = unpack(inputs["commands"], 9, 13)
    y = unpack(inputs["examples"], 49, 6, True)
    heads, order, clauses = align(x, y)
    base, repeat, rules = motifs(heads, clauses)
    snapshot = compile_table(api, base, order, repeat, rules)
    recovered = restore(api, snapshot)
    check(all(decode(recovered, "compose", {}, a) == b for a, b in zip(x, y, strict=True)))
    return dict(
        snapshot=snapshot,
        chunks=[[list(a), list(b)] for a, b in sorted(clauses.items())],
        rows=len(x),
        elapsed=perf_counter() - tic,
    )


def predict(api, inputs):
    check(
        inputs.keys() == {"commands", "snapshot"}
        or inputs.keys() == {"commands", "snapshot", "chunks"}
    )
    x = unpack(inputs["commands"], 9, 13)
    tic = perf_counter()
    tables = restore(api, inputs["snapshot"])
    load = perf_counter() - tic
    chunks = {tuple(a): tuple(b) for a, b in inputs.get("chunks", [])}
    panels = []
    for mode in ("phrase",) if chunks else tuple(m for m in MODES if m != "phrase"):
        tic = perf_counter()
        out = pack([decode(tables, mode, chunks, command) for command in x])
        panels.append(dict(mode=mode, seconds=perf_counter() - tic, prediction=out))
    return dict(panels=panels, read=load)
