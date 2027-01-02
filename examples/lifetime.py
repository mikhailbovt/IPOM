"""Publish, continue, change one mechanism and return to older code over new facts."""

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
    Region,
    Schema,
    SystemImage,
    decode,
)

RUN = Call("meter", {"x": "reading"}, {"y": "estimate"})
ROW = torch.tensor([[1.0, 0.5]], dtype=torch.float64)


def build(ctx):
    if ctx.kernel is None or ctx.kernel.width != 2 or type(ctx.parameters) is not float:
        raise ValueError("wrong meter format")

    def measure(inputs, state):
        trace = ctx.kernel(inputs["x"][:, None], state=state)
        return Change({"y": ctx.parameters * trace.values[:, 0]}, trace.state)

    return measure


def release(driver, scale):
    field = Schema("reading", 2, "relative", "sensor")
    estimate = Schema("estimate", 2, "relative", "display")
    state = Schema("carry", 2, "latent", "kernel")
    region = Region("meter", "1", {"x": field}, {"y": estimate}, carry=state)
    return SystemImage.create(
        "instrument",
        str(scale),
        [
            Package.kernel(Kernel(2, dtype=torch.float64, seed=27), "1"),
            driver.package(region, scale, assets=("kernel",)),
        ],
        {
            "reading": Access("sensor", field, readers=("meter",), observed=True),
            "estimate": Access("display", estimate, writers=("meter",)),
        },
    )


def check(trial):
    trial.observe("reading", ROW, source="isolated-test")
    trial.run(RUN)
    prediction = trial.read("estimate")
    return {"shape": prediction.shape == (1, 2), "finite": bool(prediction.isfinite().all())}


def main(root):
    code = Path(__file__).read_bytes()
    driver = Driver.bind("meter", code, build)
    old, new = release(driver, 1.0), release(driver, 0.5)
    path = root / "operator.db"
    scope = dict(owner="operator", application="instrument")
    with Life(path, **scope, create=True) as life:
        initial = life.stage(life.head(), old, [driver])
        initial.check(code, check)
        start = initial.publish("start").stamp
        job = life.edit(start, image=old.digest, drivers=[driver])
        assert job.addresses() == ()
        job.observe("reading", ROW, source="sample-1")
        job.run(RUN)
        issue = job.commit("read-1", release="estimate")
        print("First estimate", decode(issue.response)["value"])
        assert job.commit("read-1", release="estimate").response is None

    with Life(path, **scope) as life:
        restored = life.edit(issue.stamp, image=old.digest, drivers=[driver])
        assert restored.clocks() == {"meter": 1}
        restored.cancel()
        upgrade = life.stage(issue.stamp, new, [driver], replaces=old.digest)
        upgrade.check(code, check)
        print("Reset private carry for", upgrade.change.reset)
        active = upgrade.publish("upgrade").stamp
        job = life.edit(active, image=new.digest, drivers=[driver])
        assert job.addresses() == ("reading",)
        job.observe("reading", ROW * 3, source="sample-2")
        job.run(RUN)
        later = job.commit("read-2", release="estimate")
        restore = life.stage(later.stamp, old, [driver], replaces=new.digest)
        restore.check(code, check)
        current = restore.publish("return").stamp
        again = life.edit(current, image=old.digest, drivers=[driver])
        assert torch.equal(again.read("reading"), ROW * 3)
        assert life.verify() == current
        print("Latest observation still present at generation", current.generation)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder))
