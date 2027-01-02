"""A checkpoint coordinates event registration and learning on the same installed K."""

from actuate import instrument, issue, learn, simulate
from passage import (
    STRIDE,
    Evidence,
    Instrument,
    Path,
    action,
    asdict,
    cabinet,
    empty,
    epoch,
    ids,
    ipom,
    json,
    np,
    perf_counter,
    query,
    register,
    restore,
    review,
    stamp_clock,
    torch,
)


def exercise(probe):
    return dict(**review(probe), motor=simulate(probe))


def update(home, book, head, drivers, image, day):
    with np.load(home / f"lesson{day}.npz") as f:
        data = torch.from_numpy(f["x"])
        kinds = f["jobs"]
    forecasts = []
    attempts = []
    decisions = []
    stamps = []
    for j, k in enumerate(kinds):
        code = f"d{day}n{j}"

        def observed(j=j):
            return torch.from_numpy(np.load(home / f"response{day}_{j}.npy", allow_pickle=False))

        head, pred, after, kept = learn(book, head, drivers, image, code, int(k), data[j], observed)
        forecasts.append(pred.numpy())
        attempts.append(after.numpy())
        decisions.append(kept)
        stamps.append(head.generation)
    np.savez(
        home / f"result{day}.npz",
        forecasts=forecasts,
        adjusted=attempts,
        kept=decisions,
        generation=stamps,
    )
    return head, len(decisions), sum(decisions)


def test(home, book, head, drivers, image, day, records):
    def predict(k, x):
        probe = book.edit(head, image=image.digest, drivers=drivers)
        outcome = issue(probe, k, torch.from_numpy(x), "exercise")
        probe.cancel()
        assert book.head() == head
        return outcome.numpy()

    with np.load(home / f"tests{day}.npz", allow_pickle=False) as f:
        held = {label: np.stack([predict(i, x) for i, x in enumerate(f[label])]) for label in f}
    valid = records[:, 0] != 0
    conditions = records[:, [2, 3, 4, 1]] / np.array([4.0, 4.0, 4.0, 1000.0]) - 1
    # Keep the typed batch fixed. Rows without a grant never produce an action.
    conditions[~valid] = 0.0
    actual = np.vstack([predict(2, x) for x in np.split(conditions, 3)])
    actual[~valid] = 0.0
    held.update(act=actual, permitted=valid)
    np.savez(home / f"transfer{day}.npz", **held)
    return int(valid.sum())


def run(home, owner, day):
    model = Instrument.restore(home / "model.npz")
    image, drivers, material = cabinet(model, [instrument(model)])
    path = home / "owner.db"
    pin = home / "active.json"
    live = action == "advance"
    create = live and day == 0
    start = perf_counter()
    with ipom.Life(path, owner=owner, application="editions", create=create, prepared=True) as book:
        if create:
            registration = book.stage(book.head(), image, drivers)
            registration.check(material, exercise)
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
            activated = 0
            routed = []
            before = archive.count
            block = np.load(home / f"events{day}.npy", mmap_mode="r", allow_pickle=False)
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
            receipt.update(
                activations=activated, ingest=elapsed - loaded, commit=perf_counter() - elapsed
            )
            start_lesson = perf_counter()
            head, count, kept = update(home, book, head, drivers, image, day)
            receipt.update(lessons=count, kept=kept, training=perf_counter() - start_lesson)
            pin.write_text(json.dumps(dict(head=asdict(head), owner=owner, image=image.digest)))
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
        if not live:
            receipt["performed"] = test(home, book, head, drivers, image, day, data["both"])
    receipt["disk"] = path.stat().st_size
    receipt["elapsed"] = perf_counter() - start
    return receipt


if __name__ == "__main__":
    with torch.no_grad():
        print(
            json.dumps({name: run(Path(name), name, int(epoch)) for name in ids}, allow_nan=False)
        )
