# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Cold worker for every transition. No import path to the executor or the judge."""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

site, distribution, history, sources, step, *actors = sys.argv[1:]
sys.path[:0] = [distribution, site, history, sources]
import cell as c
import numpy as np
import torch
from front import Instrument
from station import Life, put

import ipom

assert Path(ipom.__file__).parent == Path(distribution) / "ipom" and torch.get_num_threads() == 1
assert {"plant", "judge", "calibration", "numeric", "factory", "world"}.isdisjoint(sys.modules)
torch.use_deterministic_algorithms(True)


def process(s, x):
    def old(enable):
        words = torch.from_numpy(np.load(s.home / "questions1825.npy", allow_pickle=False))
        with np.load(s.home / "tests1825.npz", allow_pickle=False) as test:
            rows = torch.from_numpy(test["fresh"])
        s.recall(words, rows, enable)

    def start(tag, which):
        s.start(tag, x[which + "Lines"], x[which + "Background"], x[which + "Menu"])

    if step == "open":
        assert s.stamp.generation == 66
        s.switch("attach", "bench")
        draft = s.draft()
        put(draft, "order", mark=x["mark"][None])
        draft.run(c.AIM)
        s.commit(draft, "firstMark")
        old(True)
        s.issue("camera", "sensor", torch.zeros(1, 1, dtype=c.D))
        s.issue("code", "bridge", x["pairs"])
        for k in c.DRIVES:
            s.calibration(k, k, x["offers"], x["corners"])
    elif step == "link":
        for area, key in (
            ("camera", "sensor"),
            ("code", "bridge"),
            ("axis", "axis"),
            ("rotor", "rotor"),
        ):
            s.train(area, key, x[key + "Outcome"])
        s.inspect("initial", x["tests"])
        s.issue("science", "induce", x["orders"])
    elif step == "run":
        s.train("science", "induce", x["induceOutcome"])
        s.switch("guided", "plan")
        start("firstCycle", "sceneA")
        s.finish("firstCycle")
        for k in c.DRIVES:
            s.issue(k, "monitor" + k, x["monitor"])
    elif step == "detect":
        gaps = []
        for k in c.DRIVES:
            key = "monitor" + k
            actual = x[key + "Outcome"]
            s.receive(key, actual, dismiss=True)
            gaps.append((x[key + "Proposed"] - actual).square().mean().sqrt())
        g = torch.stack(gaps)
        s.push("monitorError", g)
        if (g > 0.08).sum() != 1:
            raise ValueError("unresolved change")
        area = c.DRIVES[int(g.argmax())]
        s.retire(area)
        s.calibration(area, "repair", x["offers"], x["corners"])
    elif step == "update":
        entries = s.draft()
        pending = entries.pending()
        assert len(pending) == 17 and not any(pending.values())
        entries.cancel()
        s.train(c.DRIVES[int(x["changed"])], "repair", x["repairOutcome"])
        s.inspect("fixed", x["tests"])
        s.issue("science", "renew", x["orders"])
    elif step == "resume":
        s.train("science", "renew", x["renewOutcome"])
        s.switch("reguided", "plan")
        start("secondCycle", "sceneA")
        s.finish("secondCycle")
        start("interrupt", "sceneB")
    elif step == "cold":
        # The new process receives none of the matrices, labels or first-scene previews.
        s.finish("interrupt")
        start("novel", "sceneC")
        s.finish("novel")
        s.calibration("pulse", "future", x["offers"], x["corners"])
    elif step == "further":
        s.train("pulse", "future", x["futureOutcome"])
    elif step == "last":
        s.inspect("end", x["tests"])
        old(False)
        s.denial("permit", complete=True)
        start("later", "sceneD")
        s.finish("later")
    else:
        raise ValueError("unknown phase")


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
        s = Life(home, model, book, start, base.get("mode", "heritage"))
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
