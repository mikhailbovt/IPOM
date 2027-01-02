"""Identical typed branch interface and finite read budget for all participants."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch


def sha(buf):
    return sha256(buf).hexdigest()


def attributes(ipom, record):
    return sha(ipom.encode(record))


class Plan:
    def __init__(self, ipom, algo, tag, revision, lanes):
        self.ipom, self.algo, self.tag, self.revision = ipom, algo, tag, revision
        self.v = v = ipom.Schema("position", 2, "grid", "global")
        self.u = u = ipom.Schema("drive", 1, "force", "device")
        cells = tuple("cell" + str(j) for j in range(4))
        ports = {"start": ipom.Access("start", v, cells, observed=True)}
        for j in range(4):
            ports["u" + str(j)] = ipom.Access("drive", u, cells, observed=True)
            ports["p" + str(j)] = ipom.Access("simulated", v, cells, cells)
        self.manager = ipom.Session(tag, ports, batch=lanes, capacity=4)
        self.active = {}
        self.manager.cite("open-order")
        for j in range(4):
            self.manager.observe(
                "u" + str(j), torch.zeros(lanes, 1, dtype=torch.double), source="neutral-" + str(j)
            )

    def bind(self, cell, data, replace=False):
        api = self.ipom
        before = self.active.get(cell)
        assert (before is not None) == replace
        self.manager.cite(data["source"])
        previous = attributes(api, before) if before is not None else None
        spec = api.Region(
            cell,
            attributes(api, data),
            {"value": self.v, "action": self.u},
            {"value": self.v},
            support=(data["source"],),
        )

        def predict(inputs, history):
            tick = perf_counter()
            value = self.algo.query(
                data["state"], torch.cat((inputs["value"], inputs["action"]), 1)
            )
            self.arithmetic += perf_counter() - tick
            return api.Change({"value": value})

        self.manager.install(spec, predict, replaces=previous)
        self.active[cell] = data

    def store(self):
        return dict(person=self.tag, predictor=self.revision, memory=self.active)

    def revive(self, buf):
        record = self.ipom.decode(buf)
        assert record["person"] == self.tag and record["predictor"] == self.revision
        for key, data in record["memory"].items():
            self.bind(key, data)
        assert self.ipom.encode(self.store()) == buf

    def learn(self, support):
        self.algo.reset()
        items = []
        for key, raw in support.items():
            tic = perf_counter()
            state = self.algo.learn(**raw)
            duration = perf_counter() - tic
            self.bind(
                key,
                dict(source=attributes(self.ipom, raw), state=state),
                replace=key in self.active,
            )
            items.append(dict(name=key, arith=duration, bound=perf_counter() - tic))
        return dict(items=items, uses=self.algo.usage())

    def execute(self, question, value, commands, goal, chain):
        self.algo.reset()
        self.arithmetic = 0.0
        if self.algo.mode == "reverse":
            chain = chain[::-1]
        manager = self.manager
        begin = perf_counter()
        manager.observe("start", value.flatten(0, 1), source="input-" + question)
        labels = tuple("u" + str(i) for i in range(len(chain)))
        output = tuple("p" + str(i) for i in range(len(chain)))
        versions = manager.versions()
        plan = self.ipom.Program(
            tuple(chain), tuple((k, versions[k]) for k in chain), ("open-order",), self.v, self.u
        )

        def identity():
            return (
                manager.revision,
                manager.addresses(),
                manager.versions(),
                attributes(self.ipom, {k: manager.read(k) for k in manager.addresses()}),
            )

        intact = identity()
        choices = []
        observed = []
        for j in (0, 1):
            label = "alt" + str(j)
            updates = {key: commands[:, j, :, i].reshape(-1, 1) for i, key in enumerate(labels)}
            branch = manager.imagine(label, **updates)
            path = plan.start(branch, "start", labels, output)
            signals = []
            for i, y in enumerate(output):
                event = path.advance()
                lineage = branch.explain(y)
                assert event.requested == (chain[i],) and event.branch == label
                assert lineage.origin == "imagined" and lineage.branch == label
                assert lineage.mechanisms == frozenset(plan.catalog)
                assert set(self.active[name]["source"] for name in chain) <= lineage.sources
                observed.append(
                    dict(
                        version=versions[chain[i]],
                        layer=i,
                        branch=label,
                        lineage=sorted([list(a) for a in lineage.mechanisms]),
                        name=chain[i],
                        width=len(event.active),
                    )
                )
                signals.append(branch.read(y).reshape_as(value))
            assert not path.remaining
            choices.append(torch.stack(signals, 2))
            branch.cancel()
            assert intact == identity()
        stack = torch.stack(choices, 1)
        scores = (stack[:, :, :, -1] - goal[:, None]).square().mean(-1)
        pick = scores.argmin(dim=1)
        return dict(
            values=stack,
            choice=pick,
            score=scores,
            trace=observed,
            protected=True,
            elapsed=perf_counter() - begin,
            arith=self.arithmetic,
            uses=self.algo.usage(),
        )


def run_one(ipom, networks, station, d, role, seed, model, mode, ram):
    start = perf_counter()
    conf = d["config"]
    tag = f"{seed}-{model}-{mode}"
    identity = "control-" + model
    obj = None
    if model in conf["methods"]:
        weight = Path(f"{seed}-{model}.pt")
        identity = sha(weight.read_bytes())
        obj = networks.Predictor(ipom, model, conf["seeds"][seed], conf)
        state = torch.load(weight, map_location="cpu", weights_only=True)
        obj.restore(state)
    experiment = station.State(obj, model, mode, conf)
    case = d["inputs"]
    lanes = next(iter(case["questions"].values()))["value"].flatten(0, 1).size(0)
    job = Plan(ipom, experiment, tag, identity, lanes)
    front = perf_counter() - start
    tick = perf_counter()
    if role != "initial":
        job.revive(Path("in-" + tag + ".bin").read_bytes())
    load = perf_counter() - tick
    lesson = job.learn(case["observed"])
    tick = perf_counter()
    mem = ipom.encode(job.store())
    Path("out-" + tag + ".bin").write_bytes(mem)
    coded = perf_counter() - tick
    answers = {name: job.execute(name, **q) for name, q in case["questions"].items()}
    assert ipom.encode(job.store()) == mem
    if obj is not None:
        assert all(torch.equal(v, state[k]) for k, v in obj.state().items())
    path = Path("report-" + tag + ".pt")
    torch.save(dict(lessons=lesson, answers=answers), path)
    return dict(
        tag=tag,
        predictor=identity,
        restore=load,
        front=front,
        encode=coded,
        digest=sha(mem),
        size=len(mem),
        report=sha(path.read_bytes()),
        memory=ram(),
        elapsed=perf_counter() - start,
    )


@torch.no_grad()
def perform(ipom, networks, station, d, role, ram):
    roster = [run_one(ipom, networks, station, d, role, *row, ram) for row in d["roster"]]
    return dict(roster=roster)
