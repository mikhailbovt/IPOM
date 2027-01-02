"""Learn which operation comes first and pause between the actual calls.

This deliberately uses elementary arithmetic to make the expected outputs
inspectable. The scheduler also accepts trained stateless regional handlers.
"""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ipom import (
    Access,
    Call,
    Change,
    Driver,
    Kernel,
    Life,
    Package,
    ProgramStudy,
    Region,
    RuntimePolicy,
    Schema,
    SystemImage,
    decode,
)

X = Schema("position", 1, "relative", "panel")
U = Schema("control", 1, "relative", "control")
OPS = ("raiseBy", "scaleBy")
OWNER = "composition"
ISSUE = Call(OWNER, {"start": "x", "first": "a", "second": "b"}, {"forecast": "guess"})
STUDY = ProgramStudy(
    "start",
    ("first", "second"),
    ("mid", "final"),
    tuple(product(OPS, repeat=2)),
    max_loss=0.0,
    min_margin=0.01,
    budget=16,
)


def t(x):
    return torch.tensor([[float(x)]], dtype=torch.double)


def factory(ctx):
    def call(inputs, state):
        name = ctx.specification.name
        if name == OWNER:
            return Change({"forecast": inputs["start"]})
        op = torch.add if name == OPS[0] else torch.mul
        return Change({"value": op(inputs["value"], inputs["action"])})

    return call


DRIVER = Driver.bind("host", Path(__file__).read_bytes(), factory)


def app():
    parts = [Package.kernel(Kernel(2, seed=13, dtype=torch.double), "1")]
    for name in OPS:
        spec = Region(name, "1", {"value": X, "action": U}, {"value": X})
        parts.append(DRIVER.package(spec, name, assets=("kernel",)))
    plan = Region(OWNER, "1", {"start": X, "first": U, "second": U}, {"forecast": X}, requires=OPS)
    parts.append(DRIVER.package(plan, None))
    ports = {
        "x": Access("input", X, (*OPS, OWNER), observed=True),
        "a": Access("controlA", U, (*OPS, OWNER), observed=True),
        "b": Access("controlB", U, (*OPS, OWNER), observed=True),
        "guess": Access("forecast", X, writers=(OWNER,)),
        "mid": Access("first", X, OPS, OPS),
        "final": Access("second", X, writers=OPS),
        "unused": Access("independent", X, observed=True),
    }
    return SystemImage.create("lab", "1", parts, ports, policy=RuntimePolicy(capacity=3))


def install(book, image):
    def review(d):
        observe(d, (1, 2, 3), "trial")
        d.run(ISSUE)
        for part in OPS:
            d.run(Call(part, {"value": "x", "action": "a"}, {"value": "mid"}))
        return dict(finite=bool(d.read("mid").isfinite().all()))

    proposal = book.stage(book.head(), image, [DRIVER])
    proposal.check(Path(__file__).read_bytes(), review)
    proposal.publish("activate")


def observe(d, values, source):
    for k, value in zip(("x", "a", "b"), values, strict=True):
        d.observe(k, t(value), source=source + k)


def start(d):
    return d.begin_program(OWNER, "x", ("a", "b"), ("mid", "final"))


def certify(d):
    observe(d, (2, 4, 5), "shadow")
    start(d)
    while d.execution:
        d.advance_program()
    return dict(right=torch.equal(d.read("final"), t(30)))


def edit(book, image):
    return book.edit(book.head(), image=image.digest, drivers=[DRIVER])


def prepare(book, image):
    install(book, image)
    requests = []
    for tag, example in zip(("one", "two"), [(2, 3, 3), (1, 3, 2)], strict=True):
        draft = edit(book, image)
        observe(draft, example, tag)
        draft.run(ISSUE)
        requests.append(draft.commit(tag, release="guess", feedback_delay=0).stamp)
    # Only the terminal measurements arrive. The order is hidden.
    answer = (15, 8)
    note = edit(book, image)
    for i in (1, 0):
        note.feedback(requests[i], t(answer[i]), source=f"meter{i}")
    note.commit("feedback")


def main(directory):
    path = Path(directory) / "order.db"
    image = app()
    with Life(path, owner="operator", application="lab", create=True) as book:
        prepare(book, image)
        change = book.acquire(
            book.head(),
            image=image.digest,
            drivers=[DRIVER],
            region=OWNER,
            learner=STUDY,
        )
        change.check(Path(__file__).read_bytes(), certify)
        active = change.publish("trained").stamp
        trial = book.edit(active, image=image.digest, drivers=[DRIVER])
        print("Learned order", trial.program(OWNER).program.steps)
        observe(trial, (4, 5, 6), "live")
        branch = trial.imagine_program(
            "alternative", OWNER, "x", ("a", "b"), ("mid", "final"), a=t(-2)
        )
        print("If the first control were -2", branch.read("final").item())
        branch.cancel()
        start(trial)
        trial.advance_program()
        print("Intermediate", trial.read("mid").item())
        position = trial.commit("halfway").stamp

    with Life(path, owner="operator", application="lab") as book:
        draft = book.edit(position, image=image.digest, drivers=[DRIVER])
        assert draft.execution.remaining == 1
        draft.advance_program()
        issued = draft.commit("result", release="final")
        value = decode(issued.response)["value"].item()
        assert value == 54 and issued.stamp == book.verify()
        print("Published", value)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(folder)
