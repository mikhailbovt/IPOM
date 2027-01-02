# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Cold and live answers on a personal journal. No hidden world keys in this process."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

site, sitepkg, local, action, epoch, *ids = sys.argv[1:]
sys.path[:0] = [site, sitepkg, local]
import numpy as np
import torch
from desk import NQ, READ, STRIDE, WIDTH, Evidence, cabinet, empty, locate, register, stamp_clock
from front import Instrument

import ipom

assert Path(ipom.__file__).parent == Path(sitepkg) / "ipom" and torch.get_num_threads() == 1
assert "feed" not in sys.modules and "numeric" not in sys.modules
torch.use_deterministic_algorithms(True)


def review(probe):
    probe.observe("map", empty()[None], source="review-index")
    probe.observe("clock", stamp_clock(0, 0, "00" * 32), source="review-clock")
    probe.observe("cue", torch.zeros(1, NQ * 4, dtype=torch.double), source="review-words")
    probe.run(READ)
    return {"empty": bool(probe.read("lookup").eq(0).all())}


def restore(book, expected, drivers, image, folder, owner):
    assert book.head() == expected
    probe = book.edit(expected, image=image.digest, drivers=drivers)
    clock = probe.read("clock")
    table = probe.read("map")[0].clone()
    probe.cancel()
    return table, Evidence(folder, owner, clock), int(clock[0, 0])


def query(book, head, drivers, image, model, clues, archive, table, day):
    # A discarded draft has its own workspace and never provides feedback.
    job = book.edit(head, image=image.digest, drivers=drivers)
    assert torch.equal(job.read("map")[0], table)
    job.observe("cue", clues.reshape(1, -1).double(), source="fresh")
    job.run(READ)
    full = job.read("lookup").reshape(NQ, WIDTH + 4).long()
    job.cancel()
    answers = {}
    counts = {}
    for mode in ("both", "hot", "cold"):
        result, raw, hits = archive.answer(full.numpy(), day, table, mode)
        answers[mode] = result
        counts[mode] = [raw, hits]
    assert np.array_equal(answers["both"], answers["cold"])
    for off in ("observation", "request"):
        altered = model.decode(model.describe(clues, off).value)
        choice, cached = locate(altered, table, day)
        result, raw, hits = archive.answer(
            torch.cat((choice, cached.long()), 1).numpy(), day, table
        )
        answers[off] = result
        counts[off] = [raw, hits]
    assert book.head() == head
    return answers, counts


def run(home, owner, day):
    model = Instrument.restore(home / "model.npz")
    image, drivers, material = cabinet(model)
    path = home / "owner.db"
    pin = home / "active.json"
    live = action == "advance"
    create = live and day == 0
    start = perf_counter()
    with ipom.Life(path, owner=owner, application="editions", create=create, prepared=True) as book:
        if create:
            registration = book.stage(book.head(), image, drivers)
            registration.check(material, review)
            head = registration.publish("establish").stamp
            table, archive = empty(), Evidence(home, owner, None)
        else:
            fact = json.loads(pin.read_bytes())
            assert (
                set(fact) == {"head", "owner", "image"}
                and owner == fact["owner"]
                and fact["image"] == image.digest
            )
            head = ipom.Stamp(**fact["head"])
            table, archive, old = restore(book, head, drivers, image, home, owner)
            assert old < day if live else old == day
        loaded = perf_counter()
        receipt = dict(cold=loaded - start, read=archive.cold_bytes)
        if live:
            block = np.load(home / f"events{day}.npy", allow_pickle=False)
            activated = 0
            routed = []
            before = archive.count
            for j in range(0, len(block), 2048):
                raw = block[j : j + 2048]
                table, decisions, n = register(model, table, raw, archive.count)
                routed.append(decisions)
                activated += n
                archive.commit(raw)
            np.save(
                home / f"routed{day}.npy", np.concatenate(routed).astype("<i2"), allow_pickle=False
            )
            assert archive.count - before == len(block)
            elapsed = perf_counter()
            # Hypothetical changes to a draft or discarded branch cannot add evidence.
            job = book.edit(head, image=image.digest, drivers=drivers)
            job.observe("map", table[None], source=f"batch-{day}")
            clock = stamp_clock(day, archive.count, archive.state.hexdigest())
            job.observe("clock", clock, source=f"time-{day}")
            ghost = job.imagine("hypothesis", map=empty()[None])
            assert not ghost.read("map").count_nonzero() and torch.equal(
                job.read("map"), table[None]
            )
            ghost.cancel()
            head = job.commit(f"events-{day}").stamp
            assert book.lookup(f"events-{day}").stamp == head
            pin.write_text(json.dumps(dict(head=asdict(head), owner=owner, image=image.digest)))
            receipt.update(
                activations=activated, ingest=elapsed - loaded, commit=perf_counter() - elapsed
            )
        else:
            assert book.verify() == head
        clues = torch.from_numpy(np.load(home / f"questions{day}.npy", allow_pickle=False))
        before = perf_counter()
        data, reads = query(book, head, drivers, image, model, clues, archive, table, day)
        receipt.update(
            query=perf_counter() - before,
            reads=reads,
            count=archive.count,
            gen=head.generation,
            active=table.numel() * table.element_size(),
            evidence=archive.count * STRIDE,
        )
        np.savez(home / f"{action}{day}.npz", **data, index=table.numpy())
    receipt["disk"] = path.stat().st_size
    receipt["elapsed"] = perf_counter() - start
    return receipt


if __name__ == "__main__":
    with torch.no_grad():
        print(
            json.dumps({name: run(Path(name), name, int(epoch)) for name in ids}, allow_nan=False)
        )
