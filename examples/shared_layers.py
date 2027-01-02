"""Run two owners with one copy of each frozen layer on disk."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import ipom


def build(context):
    def advance(row, carry):
        out, state = context.kernel(row["x"][:, None], state=carry)
        return ipom.Change({"y": out[:, 0]}, state)

    return advance


def main(root):
    layers = ipom.LayerStore(root, 1 << 20)
    net = ipom.KernelStack(16, 3, seed=15, dtype=torch.double).regional()
    driver = ipom.Driver.bind("sensor", Path(__file__).read_bytes(), build)
    port = ipom.Schema("sample", net.width, "volts", "bench")
    state = ipom.Schema("carry", net.carry_width, "latent", "bench")
    sensor = ipom.Region("sensor", "1", {"x": port}, {"y": port}, carry=state)
    image = ipom.SystemImage.create(
        "lab",
        "1",
        [
            ipom.Package.kernel(net, "1", store=layers),
            driver.package(sensor, None, assets=("kernel",)),
        ],
        {
            "input": ipom.Access("input", port, ("sensor",), observed=True),
            "output": ipom.Access("output", port, writers=("sensor",)),
        },
    )
    assert layers.verify(image.value("kernel")) == image.external_size
    owners = [image.session(name, [driver, layers]) for name in ("north", "south")]
    call = ipom.Call("sensor", {"x": "input"}, {"y": "output"})
    for lane, session in enumerate(owners):
        session.observe(
            "input", torch.full((1, 16), 1.0 + lane, dtype=torch.double), source="sample"
        )
        session.run(call)
    assert not torch.equal(owners[0].read("output"), owners[1].read("output"))
    print(f"{len(owners)} sessions, {image.size} image bytes, {image.external_size} shared bytes")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        main(Path(tmp).resolve())
