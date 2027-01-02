"""Replace one of two estimators while sharing a single kernel."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ipom import Access, Call, Change, Driver, Kernel, Package, Region, Schema, SystemImage


def estimator(context):
    """The local host supplies this trusted code. Images supply the scale."""
    model = context.kernel
    scale = context.parameters["scale"]
    if model is None or model.width != 4 or type(scale) is not float:
        raise ValueError("incompatible estimator")

    def apply(fields, carry):
        output = model(fields["signal"][:, None, :], state=carry)
        return Change({"value": scale * output.values[:, 0]}, output.state)

    return apply


def release(version, driver, scale):
    sensor = Schema("reading", 4, "relative", "device")
    estimate = Schema("estimate", 4, "relative", "shared")
    state = Schema("carry", 4, "latent", "kernel")
    packages = [Package.kernel(Kernel(4, seed=7, dtype=torch.float64), "1")]
    ports = {"input": Access("sensor", sensor, readers=("east", "west"), observed=True)}
    for name, factor in (("east", scale), ("west", 1.0)):
        region = Region(name, "1", {"signal": sensor}, {"value": estimate}, carry=state)
        packages.append(driver.package(region, {"scale": factor}, assets=("kernel",)))
        ports[name] = Access(name, estimate, writers=(name,))
    return SystemImage.create("sensors", version, packages, ports)


def predict(image, driver):
    session = image.session("operator", [driver])
    session.observe("input", torch.ones(1, 4, dtype=torch.float64), source="sample")
    session.run(*(Call(n, {"signal": "input"}, {"value": n}) for n in ("east", "west")))
    return session.read("east"), session.read("west")


def main():
    driver = Driver.bind("estimator", Path(__file__).read_bytes(), estimator)
    first = release("1", driver, 1.0)
    second = release("2", driver, 0.75)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "v2"
        expected = second.write(path)
        installed = SystemImage.load(path, expected=expected)
    print("Changed components", first.manifest.affected(installed.manifest))
    before = predict(first, driver)
    after = predict(installed, driver)
    assert torch.equal(before[1], after[1])
    assert torch.equal(0.75 * before[0], after[0])
    print("East changed, west stayed identical.", installed.size, "bytes")


if __name__ == "__main__":
    main()
