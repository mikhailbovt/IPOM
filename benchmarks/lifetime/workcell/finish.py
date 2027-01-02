"""Read prior skills under fresh ingress names in the final examination only."""

import sys
from pathlib import Path

sys.path.insert(0, sys.argv[4])
from native import Instrument, Life, actors, asdict, c, ipom, json, np, process, step, time, torch


class Examination(Life):
    def recall(self, questions, tests, activate):
        assert not activate and step == "last"
        probe = self.draft()
        clock = probe.read("clock")
        assert clock[0, 0].item() == 1825
        archive = c.desk.Evidence(self.home, self.home.name, clock)
        index = probe.read("map")[0]
        probe.observe("cue", questions.reshape(1, -1).double(), source="inspect.cue")
        probe.run(c.desk.READ)
        lookup = probe.read("lookup").reshape(c.desk.NQ, -1).long().numpy()
        answers, bytes_read, hits = archive.answer(lookup, 1825, index)
        self.push("rights", answers)
        self.push("route", lookup)
        self.push("archive", [bytes_read, hits, archive.cold_bytes])
        for i, rows in enumerate(tests):
            value = c.actuate.issue(probe, i, rows, f"examined{i}")
            self.push("old" + str(i), value)
        probe.cancel()
        assert self.book.head() == self.stamp


def run(name):
    t0 = time.perf_counter()
    home = Path(name)
    with np.load(home / (step + "In.npz"), allow_pickle=False) as f:
        data = {k: torch.from_numpy(f[k]) for k in f}
    base = json.loads((home / "active.json").read_bytes())
    assert base["owner"] == name
    model = Instrument.restore(home / "model.npz")
    start = ipom.Stamp(**base["head"])
    with ipom.Life(home / "owner.db", owner=name, application="editions", prepared=True) as book:
        assert book.verify() == start
        assert step == "last" and start.generation == 186 and base["mode"] == "plan"
        s = Examination(home, model, book, start, base["mode"])
        assert base["image"] == s.image.digest
        t1 = time.perf_counter()
        process(s, data)
        t2 = time.perf_counter()
        end = book.verify()
        assert s.stamp == end and end.generation == start.generation + len(
            [q for q in s.log if "key" in q]
        )
        w = s.draft()
        report = dict(
            log=s.log,
            head=asdict(end),
            owner=name,
            image=s.image.digest,
            mode=s.mode,
            base=base,
            versions=w.versions(),
            clocks=w.clocks(),
            pending=w.pending(),
            ports=w.addresses(),
            revision=w.revision,
            execution=None if w.execution is None else asdict(w.execution),
        )
        w.cancel()
        t3 = time.perf_counter()
    report["timers"] = dict(open=t1 - t0, operate=t2 - t1, verify=t3 - t2)
    report["db"] = (home / "owner.db").stat().st_size
    current = {k: report[k] for k in ("head", "owner", "image", "mode")}
    (home / "active.json").write_text(json.dumps(current), encoding="utf8")
    with (home / (step + "Out.npz")).open("xb") as file:
        np.savez(file, **s.out)
    with (home / (step + "Trace.json")).open("x", encoding="utf8") as file:
        json.dump(report, file, allow_nan=False)
    print(name, step, end.generation, report["db"], round(t3 - t0, 3), flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        for name in actors:
            run(name)
