"""Predict first, accept delayed outcomes, then refine a personal calibration."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ipom import (
    Access,
    Call,
    Change,
    Driver,
    DualReadout,
    Kernel,
    Learner,
    Life,
    Package,
    Region,
    Retain,
    RuntimePolicy,
    Schema,
    SystemImage,
    decode,
)

QUERY = Call("meter", {"input": "sample"}, {"result": "estimate"})
DTYPE = torch.float64


def features(ctx, x):
    return ctx.kernel(x[:, None]).values


def meter(ctx):
    memory = None if ctx.personal is None else DualReadout.restore(ctx.personal)

    def evaluate(rows, state):
        x = rows["input"]
        if memory is None:
            result = x.new_zeros((len(x), 1))
        else:
            result = memory.predict(features(ctx, x)).fitted[:, 0]
        return Change({"result": result})

    return evaluate


def calibrate(ctx, examples):
    memory = (
        DualReadout.empty(2, 1, penalty=0.01, rate=0.9, dtype=DTYPE)
        if ctx.personal is None
        else DualReadout.restore(ctx.personal)
    )
    for event in examples:
        x = features(ctx, event.inputs["input"])
        memory = memory.update(x, event.target[:, None])
    return memory.personal()


def reassess(ctx, examples):
    # This device has an absolute calibration tolerance of 0.02.
    if all(bool((e.prediction - e.target).abs().le(0.02).all()) for e in examples):
        return Retain("within tolerance")
    return calibrate(ctx, examples)


def setup(driver):
    inputs = Schema("sensor", 2, "ratio", "local")
    result = Schema("calibration", 1, "ratio", "device")
    profile = Region("meter", "1", {"input": inputs}, {"result": result})
    return SystemImage.create(
        "calibration",
        "v1",
        [
            Package.kernel(Kernel(2, seed=83, dtype=DTYPE), "v1"),
            driver.package(profile, None, assets=("kernel",)),
        ],
        {
            "sample": Access("sensor", inputs, readers=("meter",), observed=True),
            "estimate": Access("prediction", result, writers=("meter",)),
        },
        policy=RuntimePolicy(memory="journal-v1"),
    )


def review(shadow):
    shadow.observe("sample", torch.ones(1, 2, dtype=DTYPE), source="probe")
    shadow.run(QUERY)
    return {"finite": bool(shadow.read("estimate").isfinite().all())}


def main(folder):
    material = Path(__file__).read_bytes()
    driver = Driver.bind("local", material, meter)
    learner = Learner.bind("calibrate", material, calibrate)
    image = setup(driver)
    scope = dict(owner="operator", application="calibration", memory="journal-v1")
    path = Path(folder) / "operator.db"
    with Life(path, **scope, create=True) as book:
        registration = book.stage(book.head(), image, [driver])
        registration.check(material, review)
        head = registration.publish("setup").stamp
        pending = []
        for i, sample in enumerate(([1.0, 0.0], [0.0, 1.0])):
            job = book.edit(head, image=image.digest, drivers=[driver])
            job.observe("sample", torch.tensor([sample], dtype=DTYPE), source=f"sensor-{i}")
            job.run(QUERY)
            ack = job.commit(f"ask-{i}", release="estimate", feedback_delay=1 - i)
            pending.append(ack.stamp)
            head = ack.stamp

    with Life(path, **scope) as book:
        # Outcomes arrive in reverse order. The original observations are already sealed.
        events = book.edit(head, image=image.digest, drivers=[driver])
        events.feedback(pending[1], torch.tensor([[-0.6]], dtype=DTYPE), source="outcome-1")
        events.feedback(pending[0], torch.tensor([[0.4]], dtype=DTYPE), source="outcome-0")
        base = events.commit("received").stamp
        update = book.acquire(
            base, image=image.digest, drivers=[driver], region="meter", learner=learner
        )
        update.check(material, review)
        active = update.publish("fit").stamp
        session = book.edit(active, image=image.digest, drivers=[driver])
        assert session.pending() == {}
        session.observe("sample", torch.tensor([[0.95, 0.05]], dtype=DTYPE), source="next")
        session.run(QUERY)
        ack = session.commit("evaluate", release="estimate", feedback_delay=0)
        print("Calibrated estimate", decode(ack.response)["value"].item())
        reading = book.edit(ack.stamp, image=image.digest, drivers=[driver])
        reading.feedback(ack.stamp, torch.tensor([[0.34]], dtype=DTYPE), source="outcome-2")
        stamp = reading.commit("reading").stamp
        proposal = book.acquire(
            stamp,
            image=image.digest,
            drivers=[driver],
            region="meter",
            learner=Learner.bind("reassess", material, reassess),
            allow_retention=True,
        )
        proposal.check(material, review)
        pinned = proposal.publish("reassessed").stamp

    with Life(path, **scope) as book:
        assert book.verify() == pinned
        decision = book.learning_decision(pinned, image=image.digest)
        assert decision.retention == Retain("within tolerance")
        assert decision.before == decision.after
        print("Kept calibration", decision.retention.reason)

        withdrawal = book.edit(pinned, image=image.digest, drivers=[driver])
        withdrawal.revoke("outcome-1")
        stopped = withdrawal.commit("withdraw").stamp

    with Life(path, **scope) as book:
        plan = book.plan_rebuild(stopped, image=image.digest, region="meter", prior=pinned)
        # The outcome reviewed for retention never contributed to this profile.
        assert plan.observations == ("outcome-0",)
        restored = book.rebuild(
            plan, drivers=[driver], learner=learner, reason="one measurement withdrawn"
        )
        restored.check(material, review)
        live = restored.publish("refit").stamp
        assert book.verify() == live
        report = book.learning_decision(live, image=image.digest)
        assert report.recovered_from == pinned
        print("Recalibrated from", report.observations, "without", report.lost)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        main(directory)
