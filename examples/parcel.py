"""Learn a local action, try an alternative and withdraw the training evidence."""

import torch

from ipom import Access, Call, Change, Kernel, LocalMap, Region, Schema, Session


@torch.no_grad()
def main() -> None:
    rng = torch.Generator().manual_seed(19)
    dtype = torch.float64
    kernel = Kernel(32, seed=8, dtype=dtype)
    station = LocalMap(32, 2, 1, seed=7, dtype=dtype)
    loads = torch.rand(160, 2, generator=rng, dtype=dtype)
    settings = torch.rand(160, 1, generator=rng, dtype=dtype)
    readings = loads * 0.6 + settings * 0.2
    estimate = station.fit(kernel, loads, settings, readings, penalty=0.001)

    value = Schema("quality", 2, "normalized", "yard")
    lever = Schema("setting", 1, "normalized", "panel")
    session = Session(
        "depot",
        {
            "before": Access("parcel", value, ("line",), observed=True),
            "dial": Access("device", lever, ("line",), observed=True),
            "after": Access("parcel", value, writers=("line",)),
        },
    )
    session.cite("lab readings")
    line = Region("line", "v1", {"x": value, "u": lever}, {"y": value}, support=("lab readings",))

    def operate(fields, state):
        return Change({"y": station(kernel, fields["x"], fields["u"], estimate)})

    session.install(line, operate)
    session.observe("before", torch.tensor([[0.4, 0.7]], dtype=dtype), source="scale")
    session.observe("dial", torch.tensor([[0.3]], dtype=dtype), source="setting")
    call = Call("line", {"x": "before", "u": "dial"}, {"y": "after"})
    session.run(call)
    branch = session.imagine("strong", dial=torch.tensor([[0.9]], dtype=dtype))
    branch.run(call)
    print("Estimate", session.read("after").tolist())
    print("Alternative", branch.read("after").tolist())
    assert branch.explain("after").origin == "imagined"
    assert torch.all(branch.read("after") > session.read("after"))
    branch.cancel()
    session.revoke("lab readings")
    assert session.addresses() == ("before", "dial")


if __name__ == "__main__":
    main()
