"""Per-owner drive and the adaptation contract shared by training and cold inference."""

from pathlib import Path

import torch

import ipom

ROWS = 32
DIM = 6
PART = 20
PENALTY = 0.01
THRESHOLD = 0.05
DO = ipom.Call("drive", {"signal": "signals"}, {"result": "movement"})


def motor(ctx):
    net = ipom.CommonReason(64, 2, 2, 6, dtype=torch.float64)
    net.install(ctx.parameters)
    net.eval().requires_grad_(False)
    return net


def extract(ctx, net, rows):
    x = rows.reshape(ROWS, 5)
    assert x[:, 0].eq(x[0, 0]).all() and int(x[0, 0]) == x[0, 0] and 0 <= x[0, 0] < 4
    return int(x[0, 0]), net(ctx.kernel, x[:, 1:3], x[:, 3:]).value


def coefficients(ctx):
    if ctx.personal is None:
        return torch.zeros(4, DIM, 2, dtype=torch.double), [0] * 4
    bank = ctx.personal.parameters
    seen = ctx.personal.optimizer["versions"]
    assert bank.shape == (4, DIM, 2) and len(seen) == 4
    return bank.clone(), list(seen)


def read_drive(ctx):
    bank, _ = coefficients(ctx)
    net = motor(ctx)

    def run(fields, state):
        target, z = extract(ctx, net, fields["signal"])
        return ipom.Change({"result": (z @ bank[target]).reshape(1, -1)})

    return run


def adapt(ctx, events):
    assert len(events) == 1
    event = events[0]
    bank, seen = coefficients(ctx)
    k, z = extract(ctx, motor(ctx), event.inputs["signal"])
    y = event.target.reshape(ROWS, 2)
    original = event.prediction.reshape(ROWS, 2)
    assert torch.equal(z @ bank[k], original)
    before = float((y - original).square().mean().sqrt())
    if before <= THRESHOLD:
        return ipom.Retain("inside tolerance")
    fit = ipom.OnlineRidge.empty(DIM, 2, penalty=PENALTY)
    fit = fit.update(z[None, :PART], y[None, :PART])
    new = fit.weights()[0]
    audit = z[PART:] @ new
    cost = float((audit - y[PART:]).square().mean().sqrt())
    if cost > THRESHOLD or cost >= float((original[PART:] - y[PART:]).square().mean().sqrt()):
        return ipom.Retain("no supported improvement")
    bank[k] = new
    seen[k] += 1
    return ipom.Personal(parameters=bank, optimizer={"versions": seen})


def instrument(model):
    material = Path(__file__).read_bytes()
    driver = ipom.Driver.bind("action", material, read_drive)
    weights = {k: v.detach().clone() for k, v in model.drive.weights.items()}
    x = ipom.Schema("jobs", ROWS * 5, "unit", "plant")
    y = ipom.Schema("consequence", ROWS * 2, "unit", "plant")
    task = ipom.Region("drive", "v1", {"signal": x}, {"result": y})
    ports = {
        "signals": ipom.Access("shaft", x, readers=("drive",), observed=True),
        "movement": ipom.Access("act", y, writers=("drive",)),
    }
    return driver, driver.package(task, weights, assets=("kernel",)), ports


def argument(k, x):
    assert x.shape == (ROWS, 4)
    return torch.cat((x.new_full((ROWS, 1), k), x), 1).reshape(1, -1)


def issue(job, k, x, source):
    job.observe("signals", argument(k, x), source=source)
    job.run(DO)
    return job.read("movement").reshape(ROWS, 2)


def learn(book, head, drivers, image, code, key, data, observe):
    # The sensor is consulted only after the irrevocable issuance.
    dispatch = book.edit(head, image=image.digest, drivers=drivers)
    pred = issue(dispatch, key, data, "lesson" + code)
    ack = dispatch.commit("ask" + code, release="movement", feedback_delay=1)
    assert torch.equal(pred.reshape(1, -1), ipom.decode(ack.response)["value"])
    waiting = book.edit(ack.stamp, image=image.digest, drivers=drivers)
    assert waiting.pending() == {"ask" + code: False}
    waiting.run(DO)
    assert torch.equal(waiting.read("movement").reshape(ROWS, 2), pred)
    ready = waiting.commit("lag" + code).stamp
    target = observe()
    feedback = book.edit(ready, image=image.digest, drivers=drivers)
    feedback.feedback(ack.stamp, target.reshape(1, -1), source="label" + code)
    received = feedback.commit("receive" + code).stamp
    material = Path(__file__).read_bytes()
    learner = ipom.Learner.bind("verified", material, adapt)
    proposed = book.acquire(
        received,
        image=image.digest,
        drivers=drivers,
        region="drive",
        learner=learner,
        allow_retention=True,
    )
    checked = []

    def exercise(w):
        result = issue(w, key, data, "guard" + code)
        checked.append(result)
        return dict(
            healthy=bool(torch.isfinite(result).all()),
            bounds=bool((result - target).square().mean().sqrt() <= THRESHOLD),
        )

    checks = proposed.check(material, exercise)
    assert all(checks.values())
    stamp = proposed.publish("assess" + code).stamp
    note = book.learning_decision(stamp, image=image.digest)
    assert note.requests == ("ask" + code,) and note.observations == ("label" + code,)
    retain = note.retention is not None
    assert retain == (note.before == note.after)
    return stamp, pred, checked[0], retain


def simulate(draft):
    jobs = torch.zeros(ROWS, 4, dtype=torch.double)
    return bool(issue(draft, 0, jobs, "devicecheck").isfinite().all())
