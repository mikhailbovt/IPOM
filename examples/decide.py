"""Learn an order, compare two future paths and correct an unused option."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import ipom

X = ipom.Schema("position", 1, "metre", "rail")
U = ipom.Schema("command", 1, "tick", "dial")
PARTS = ("shift", "gain")
OPTIONS = (("a", "b"), ("c", "d"))
SCRATCH = ("mid", "end")
SELECTED = ("first", "second")
POLICY = ipom.Planner("order", 2, 2)
ASK = ipom.Call("order", dict(value="x", u="a", v="b"), {"forecast": "estimate"})
FIRST = ipom.Call(
    "pilot",
    dict(initial="x", target="goal", action0="a", action1="b", action2="c", action3="d"),
    dict(selected0="first", selected1="second"),
)


def build(ctx):
    name = ctx.specification.name
    if name == "order":
        return lambda row, h: ipom.Change({"forecast": row["value"]})
    step = {"shift": torch.add, "gain": torch.mul}[name]
    return lambda row, h: ipom.Change({"value": step(row["value"], row["action"])})


CODE = Path(__file__).read_bytes()
HOST = ipom.Driver.bind("rail", CODE, build)
DRIVERS = [HOST, POLICY.driver()]


def make_image(baseline):
    packages = [ipom.Package.kernel(ipom.Kernel(2, seed=13, dtype=torch.double), "1")]
    for name in PARTS:
        region = ipom.Region(name, "1", {"value": X, "action": U}, {"value": X})
        packages.append(HOST.package(region, None, assets=("kernel",)))
    owner = ipom.Region("order", "1", dict(value=X, u=U, v=U), {"forecast": X}, requires=PARTS)
    version = "1" if baseline else "2"
    packages.extend(
        (HOST.package(owner, None), POLICY.package("pilot", version, X, U, baseline=baseline))
    )
    ports = {
        "x": ipom.Access("start", X, (*PARTS, "order", "pilot"), observed=True),
        "goal": ipom.Access("target", X, ("pilot",), observed=True),
        "estimate": ipom.Access("estimate", X, writers=("order",)),
        "mid": ipom.Access("middle", X, PARTS, PARTS),
        "end": ipom.Access("end", X, ("pilot",), PARTS),
    }
    for key in "abcd":
        ports[key] = ipom.Access(key, U, (*PARTS, "order", "pilot"), observed=True)
    for key in SELECTED:
        ports[key] = ipom.Access(key, U, PARTS, ("pilot",))
    return ipom.SystemImage.create("rail", version, packages, ports)


def scalar(value):
    return torch.tensor([[float(value)]], dtype=torch.double)


def inputs(draft, tag, goal=12):
    for name, value in zip(("x", "goal", "a", "b", "c", "d"), (2, goal, 1, 3, 4, 2), strict=True):
        draft.observe(name, scalar(value), source=tag + name)


def choose(draft):
    return ipom.choose_program(draft, "pilot", "x", "goal", OPTIONS, SCRATCH, SELECTED, limit=4)


def review(draft, baseline, ready):
    inputs(draft, "test")
    if baseline:
        draft.run(FIRST)
    else:
        choose(draft)
    if ready:
        draft.begin_program("order", "x", SELECTED, SCRATCH)
        draft.advance_program()
        draft.advance_program()
    else:
        draft.run(ASK)
        for name in PARTS:
            draft.run(ipom.Call(name, {"value": "x", "action": "a"}, {"value": "mid"}))
    expected = 1 if baseline else 4
    return dict(control=bool(draft.read("first").item() == expected))


def publish(candidate, name, baseline=True, ready=False):
    candidate.check(CODE, lambda view: review(view, baseline, ready))
    return candidate.publish(name).stamp


def install(book):
    base, upgraded = make_image(True), make_image(False)
    head = publish(book.stage(book.head(), base, DRIVERS), "start")
    job = book.edit(head, image=base.digest, drivers=DRIVERS)
    inputs(job, "issue")
    job.run(ASK)
    issued = job.commit("ask", release="estimate", feedback_delay=0)
    data = book.edit(issued.stamp, image=base.digest, drivers=DRIVERS)
    data.feedback(issued.stamp, scalar(9), source="measurement")
    before = data.commit("learn").stamp
    study = ipom.ProgramStudy(
        "value",
        ("u", "v"),
        SCRATCH,
        (PARTS, PARTS[::-1]),
        max_loss=0.0,
        min_margin=1.0,
        budget=4,
    )
    fit = book.acquire(before, image=base.digest, drivers=DRIVERS, region="order", learner=study)
    accepted = publish(fit, "fit", ready=True)
    change = book.stage(accepted, upgraded, DRIVERS, replaces=base.digest)
    publish(change, "activate", baseline=False, ready=True)
    return upgraded.digest


def main():
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "rail.db"
        with ipom.Life(db, owner="example", application="rail", create=True) as book:
            image = install(book)
            draft = book.edit(book.head(), image=image, drivers=DRIVERS)
            choice = choose(draft)
            print("Squared errors", choice.scores[:, 0].tolist())
            print("Chosen option", choice.index.item())
            draft.begin_program("order", "x", SELECTED, SCRATCH)
            draft.advance_program()
            pause = draft.commit("pause").stamp
        with ipom.Life(db, owner="example", application="rail") as book:
            draft = book.edit(pause, image=image, drivers=DRIVERS)
            draft.advance_program()
            print("Result", draft.read("end").item())
            removed = draft.observe("a", scalar(2), source="late")
            print("Invalidated", removed)
            print("Revised option", choose(draft).index.item())
            draft.commit("revised")


if __name__ == "__main__":
    main()
