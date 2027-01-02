"""Bounded active index in W, a tagged A and an owner-bound stream of evidence.

The host issues and validates access to the append-only records. The IPOM bridge
supplies canonical cue predictions. No archive identifier appears in a question.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from front import Instrument

import ipom

SIZE = 512
HOT = 32
WIDTH = 7
SCALE = 2**24
INDEX = 3 * SIZE
PUBLISHED = INDEX + HOT * (WIDTH + 1)
NQ = 96
STRIDE = 36
READ = ipom.Call("desk", {"cue": "cue", "map": "map", "clock": "clock"}, {"lookup": "lookup"})


def index_model(context):
    reader = ipom.CommonReason(64, 32, 24, 28, dtype=torch.float64)
    reader.install(context.parameters)
    reader.eval().requires_grad_(False)

    class Pair:
        core = context.kernel

    dispatch = Pair()
    dispatch.reader = reader

    def apply(fields, state):
        words = fields["cue"].reshape(NQ, 4).long()
        actual = Instrument.describe(dispatch, words)
        kinds = Instrument.decode(actual.value)
        area = fields["map"][0]
        day = fields["clock"][0, 0]
        choices, carried = locate(kinds, area, int(day))
        out = torch.cat((choices.double(), carried), 1)
        return ipom.Change({"lookup": out.reshape(1, -1)})

    return apply


def field(name, n):
    return ipom.Schema(name, n, "records", "desk")


def cabinet(model, additional=(), version="v1"):
    material = Path(__file__).read_bytes() + Path(__file__).with_name("front.py").read_bytes()
    driver = ipom.Driver.bind("locate", material, index_model)
    data = {k: field(k, v) for k, v in (("cue", NQ * 4), ("map", PUBLISHED), ("clock", 34))}
    answers = field("lookup", NQ * (4 + WIDTH))
    region = ipom.Region("desk", "v1", data, {"lookup": answers})
    weights = {k: t.detach().clone() for k, t in model.reader.weights.items()}
    packages = [
        ipom.Package.kernel(model.core, "v1"),
        driver.package(region, weights, assets=("kernel",)),
    ]
    access = {k: ipom.Access(k, item, readers=("desk",), observed=True) for k, item in data.items()}
    access["lookup"] = ipom.Access("lookup", answers, writers=("desk",))
    drivers = [driver]
    for provider, package, ports in additional:
        packages.append(package)
        drivers.append(provider)
        assert set(access).isdisjoint(ports)
        access.update(ports)
    image = ipom.SystemImage.create("editions", version, packages, access)
    return image, drivers, material


def empty():
    return torch.zeros(PUBLISHED, dtype=torch.double)


def unpack(v):
    meta = v[:INDEX].long().reshape(3, SIZE).numpy().copy()
    flags = v[INDEX : INDEX + HOT].bool()
    matrix = v[INDEX + HOT :].reshape(WIDTH, HOT)
    return meta, ipom.KeyMemory(matrix, flags, HOT)


def pack(desk, cache):
    return torch.cat(
        (torch.from_numpy(desk.ravel()).double(), cache.present.double(), cache.matrix.flatten())
    )


def register(instrument, index, block, base):
    """Route every input. Only the last write to each hot slot survives the batch."""
    assert len(block) > 0 and 0 <= base < base + len(block) < SCALE
    inferred = []
    for offset in range(0, len(block), 2048):
        ids = torch.tensor(block[offset : offset + 2048, :4], dtype=torch.long)
        actual = instrument.decode(instrument.describe(ids).value)
        assert (actual[:, 3] == 0).all()
        inferred.append((actual[:, :3] @ torch.tensor([64, 8, 1])).numpy())
    keys = np.concatenate(inferred)
    slots = np.arange(len(block), dtype=np.int64)
    desk, bank = unpack(index)
    least = np.full(SIZE, len(block), dtype=np.int64)
    last = np.full(SIZE, -1, dtype=np.int64)
    np.minimum.at(least, keys, slots)
    np.maximum.at(last, keys, slots)
    add = (least < len(block)) & (desk[0] == 0)
    desk[0, add] = base + least[add] + 1
    routed = last >= 0
    desk[1, routed] = base + last[routed] + 1
    # Revocation is a permanent deny in this profile.
    desk[2, keys[block[:, 8] == 0]] = 1
    hot = np.full(HOT, -1, dtype=np.int64)
    np.maximum.at(hot, keys % HOT, slots)
    changes = 0
    for h, j in enumerate(hot):
        if j >= 0:
            value = torch.tensor([keys[j], base + j + 1, *block[j, 4:]], dtype=torch.double)
            bank = bank.update(h, value / SCALE)
            changes += 1
    return pack(desk, bank), keys, changes


def locate(decoded, index, day):
    """No dereference here. A cold answer has only a reference to the custodian."""
    desk, bank = unpack(index)
    tags = decoded[:, :3] @ torch.tensor([64, 8, 1])
    output = torch.zeros(len(tags), 4, dtype=torch.long)
    data = torch.zeros(len(tags), WIDTH, dtype=torch.double)
    for i, (tag, op) in enumerate(zip(tags.tolist(), decoded[:, 3].tolist(), strict=True)):
        if op == 3:
            family = np.flatnonzero(
                (desk[1] > 0) & (desk[2] == 0) & (np.arange(SIZE) // 8 == tag // 8)
            )
            if len(family) != 1:
                continue
            tag = int(family[0])
            op = 2
        if op not in (1, 2) or desk[2, tag]:
            continue
        ref = int(desk[op - 1, tag])
        if not ref:
            continue
        output[i, 0:3] = torch.tensor([tag, ref, op])
        slot = tag % HOT
        if bank.present[slot]:
            cached = bank.read(torch.tensor([slot]))[0] * SCALE
            if cached[0] == tag and cached[1] == ref:
                output[i, 3] = 1
                data[i] = cached
    return output, data


def stamp_clock(day, count, digest):
    return torch.tensor([[day, count, *bytes.fromhex(digest)]], dtype=torch.double)


class Evidence:
    """Access is provided by an application custodian, not a free copy in the model."""

    def __init__(self, folder, owner, clock):
        self.folder = Path(folder)
        self.file = self.folder / "evidence.bin"
        self.owner = owner
        self.state = sha256(owner.encode("ascii"))
        self.count = 0
        if clock is None:
            with self.file.open("xb"):
                pass
        else:
            self.count = int(clock[0, 1])
            if self.file.stat().st_size != self.count * STRIDE:
                raise ValueError("wrong extent")
            with self.file.open("rb") as f:
                for piece in iter(lambda: f.read(65536), b""):
                    self.state.update(piece)
            if self.state.digest() != bytes(clock[0, 2:].long().tolist()):
                raise ValueError("wrong owner or evidence")
        self.cold_bytes = self.file.stat().st_size

    def commit(self, rows):
        payload = rows.astype("<i4", copy=False).tobytes()
        assert len(payload) == len(rows) * STRIDE
        with self.file.open("ab") as f:
            assert f.tell() == STRIDE * self.count
            f.write(payload)
            f.flush()
            import os

            os.fsync(f.fileno())
        self.count += len(rows)
        self.state.update(payload)

    def answer(self, routing, day, index, mode="both"):
        rights = index[2 * SIZE : 3 * SIZE]
        responses = np.zeros((len(routing), 5), dtype=np.int64)
        count = 0
        fast = 0
        with self.file.open("rb", buffering=0) as f:
            for i, row in enumerate(routing):
                tag, ref, op, available = map(int, row[:4])
                if ref == 0:
                    continue
                assert rights[tag] == 0 and op in (1, 2) and 1 <= ref <= self.count
                assert int(index[tag + (op - 1) * SIZE]) == ref
                if available and mode != "cold":
                    assert tag == row[4] and ref == row[5]
                    when, item, reason, task, until = map(int, row[6:])
                    fast += 1
                elif mode != "hot":
                    f.seek((ref - 1) * STRIDE)
                    raw = f.read(STRIDE)
                    when, item, reason, task, until = map(int, np.frombuffer(raw, dtype="<i4")[4:])
                    count += 1
                else:
                    continue
                assert when <= day and until != 0
                if item and (op == 1 or day < until):
                    responses[i] = [ref, when, item, reason, task]
        return responses, count * STRIDE, fast
