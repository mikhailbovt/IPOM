"""Five cooperating regions for a small calibration and sequencing problem.

All inputs are CPU float64 batches. The stations share a learned representation.
The shift register runs on a separate branch and never sees station outputs.
"""

from itertools import product
from pathlib import Path

import torch

import ipom

STATIONS = ("north", "south")
OWNER = "path"
ACTIONS = ("u", "v", "w")
TRAIN_INPUT = ("start", "s0", "s1", "s2")
TRAIN_OUTPUT = ("mid1", "mid2", "end")
LIVE_INPUT = ("new", "f0", "f1", "f2")
LIVE_OUTPUT = ("next1", "next2", "result")
PROBE = ipom.Call(
    OWNER, dict(zip(("value", *ACTIONS), TRAIN_INPUT, strict=True)), {"forecast": "guess"}
)
LOOKUP = ipom.Call("offset", {"key": "lot"}, {"value": "correction"})
COUNT = ipom.Call("meter", {"value": "correction"}, {"sum": "total"})
SPARE = ipom.Call("south", {"value": "reserve", "action": "load"}, {"value": "check"})
DTYPE = torch.float64


def source():
    return Path(__file__).read_bytes()


def station(name):
    return ipom.Call(name, {"value": "start", "action": "s0"}, {"value": "mid1"})


def controls(view, slots, batch, prefix):
    """Put three actions and the initial coordinates on separate observed ports."""
    for key, field in zip(slots, batch.split((2, 1, 1, 1), dim=1), strict=True):
        view.observe(key, field, source=prefix + key)


def study(max_loss, min_margin):
    return ipom.ProgramStudy(
        "value",
        ACTIONS,
        TRAIN_OUTPUT,
        tuple(product(STATIONS, repeat=3)),
        max_loss=max_loss,
        min_margin=min_margin,
        budget=48,
    )


def bridge(ctx):
    shared = ipom.CommonReason(ctx.kernel.width, 3, 1, 6, dtype=DTYPE)
    shared.install(ctx.assets["bridge"])
    return shared.eval().requires_grad_(False)


def features(kernel, shared, inputs):
    action = inputs["action"]
    observed = torch.cat((inputs["value"], torch.ones_like(action)), dim=1)
    return shared(kernel, observed, action, scan="unbound").value


def labels(column):
    values = column[:, 0]
    if not torch.equal(values, values.round()):
        raise ValueError("lot labels must be integers")
    return values.to(torch.int64)


def build(ctx, trace):
    name = ctx.specification.name
    if name == OWNER:
        # Baseline for soliciting terminal outcomes before acquiring an order.
        return lambda x, h: ipom.Change({"forecast": x["value"]})
    if name == "meter":

        def accumulate(inputs, state):
            value = inputs["value"]
            total = value if state is None else state + value
            return ipom.Change({"sum": total}, total)

        return accumulate
    if name == "offset":
        bank = ipom.KeyMemory(**ctx.personal.associative) if ctx.personal else None

        def lookup(inputs, state):
            keys = labels(inputs["key"])
            if bank is None:
                return ipom.Change({"value": keys.new_zeros((len(keys), 2), dtype=DTYPE)})
            return ipom.Change({"value": bank.read(keys)})

        return lookup
    if name not in STATIONS:
        raise ValueError("unknown region")
    shared = bridge(ctx)
    weights = ctx.personal.parameters if ctx.personal else None

    def operate(inputs, state):
        if trace is not None:
            trace.append(name)
        if weights is None:
            return ipom.Change({"value": inputs["value"]})
        x = features(ctx.kernel, shared, inputs)
        return ipom.Change({"value": (x[:, None] @ weights)[:, 0]})

    return operate


def driver(trace=None):
    return ipom.Driver.bind("line", source(), lambda ctx: build(ctx, trace))


def local_fit(ctx, examples):
    """Fit a new law only from measurements issued under the untrained version."""
    if ctx.personal is not None or ctx.specification.name not in STATIONS or len(examples) != 8:
        raise ValueError("eight outcomes and an untrained station are required")
    shared = bridge(ctx)
    fit = ipom.OnlineRidge.empty(
        6, 2, batch=len(examples[0].target), penalty=ctx.parameters, dtype=DTYPE
    )
    for sample in examples:
        x = features(ctx.kernel, shared, sample.inputs)
        fit = fit.update(x[:, None], sample.target[:, None])
    return ipom.Personal(parameters=fit.weights(), optimizer=fit.to_bytes())


def offsets(ctx, examples):
    """Bind one correction to each lot in a previously empty, finite key space."""
    if ctx.personal is not None or ctx.specification.name != "offset" or len(examples) != 1:
        raise ValueError("one initial measurement is required")
    (sample,) = examples
    keys = labels(sample.inputs["key"]).tolist()
    if sorted(keys) != list(range(len(keys))):
        raise ValueError("expected one reading per distinct lot")
    memory = ipom.KeyMemory.empty(len(keys), 2, writes=len(keys))
    for key, value in zip(keys, sample.target, strict=True):
        memory = memory.update(key, value)
    return ipom.Personal(
        associative={
            "matrix": memory.matrix,
            "present": memory.present,
            "remaining": memory.remaining,
        }
    )


def learner(name):
    if name == "offset":
        return ipom.Learner.bind("lot-map", source(), offsets)
    if name in STATIONS:
        return ipom.Learner.bind("local-qr", source(), local_fit)
    raise ValueError("unknown local learner")


def application(kernel, shared, penalty, *, memory="delta-v1"):
    """Assemble a fixed image. This does not install a single personal skill."""
    host = driver()
    state = ipom.Schema("position", 2, "relative", "track")
    control = ipom.Schema("control", 1, "relative", "motor")
    code = ipom.Schema("label", 1, "index", "lot")
    offset = ipom.Schema("correction", 2, "relative", "calibration")
    parts = [
        ipom.Package.kernel(kernel, "1"),
        ipom.Package.create("bridge", "bridge", "1", "paired-v1", shared, requires=("kernel",)),
    ]
    ports = {
        "guess": ipom.Access("outcome", state, writers=(OWNER,)),
        "reserve": ipom.Access("reserve", state, ("south",), observed=True),
        "load": ipom.Access("load", control, ("south",), observed=True),
        "check": ipom.Access("independent", state, writers=("south",)),
        "lot": ipom.Access("batch", code, ("offset",), observed=True),
        "correction": ipom.Access("adjustment", offset, ("meter",), ("offset",)),
        "total": ipom.Access("total", offset, writers=("meter",)),
    }
    for slots, outputs in ((TRAIN_INPUT, TRAIN_OUTPUT), (LIVE_INPUT, LIVE_OUTPUT)):
        for i, slot in enumerate(slots):
            readers = STATIONS + ((OWNER,) if slots == TRAIN_INPUT else ())
            ports[slot] = ipom.Access(slot, control if i else state, readers, observed=True)
        for j, label in enumerate(outputs):
            ports[label] = ipom.Access(label, state, STATIONS if j < 2 else (), STATIONS)
    for name in STATIONS:
        spec = ipom.Region(name, "1", {"value": state, "action": control}, {"value": state})
        parts.append(host.package(spec, penalty, assets=("bridge",)))
    inputs = dict(value=state, **dict.fromkeys(ACTIONS, control))
    plan = ipom.Region(OWNER, "1", inputs, {"forecast": state}, requires=STATIONS)
    mapping = ipom.Region("offset", "1", {"key": code}, {"value": offset})
    meter = ipom.Region(
        "meter", "1", {"value": offset}, {"sum": offset}, requires=("offset",), carry=offset
    )
    parts.extend((host.package(plan, None), host.package(mapping, None), host.package(meter, None)))
    policy = ipom.RuntimePolicy(memory=memory, capacity=3)
    return ipom.SystemImage.create("line", "1", parts, ports, policy=policy)


def review(view, n):
    """Run baseline handlers on a shadow. No such readings enter the real life."""
    trial = torch.full((n, 5), 0.125, dtype=DTYPE)
    controls(view, TRAIN_INPUT, trial, "trial-")
    view.observe("lot", torch.arange(n, dtype=DTYPE)[:, None], source="trial-lot")
    view.run(LOOKUP)
    view.run(COUNT)
    ok = {"meter": bool(view.read("total").isfinite().all())}
    for name in STATIONS:
        view.run(station(name))
        ok[name] = bool(view.read("mid1").isfinite().all())
    view.run(PROBE)
    ok["baseline"] = torch.equal(view.read("guess"), trial[:, :2])
    return ok


def review_order(view, n):
    sample = torch.full((n, 5), 0.25, dtype=DTYPE)
    controls(view, LIVE_INPUT, sample, "dry-")
    view.begin_program(OWNER, LIVE_INPUT[0], LIVE_INPUT[1:], LIVE_OUTPUT)
    while view.execution:
        view.advance_program()
    return {"finite": bool(view.read("result").isfinite().all())}
