"""Compare a local change and its downstream effects with shared context held fixed."""

import torch

from ipom import IPOM, ModuleSpec


@torch.no_grad()
def main() -> None:
    model = IPOM(
        [
            ModuleSpec("motion", read="velocity", write="path"),
            ModuleSpec("lighting", read="lamp", write="glow"),
            ModuleSpec("drawing", read="path", write="stroke"),
        ],
        seed=7,
    )
    velocity = torch.linspace(-1, 1, model.width, dtype=torch.float64).unsqueeze(0)
    base = model.initial_state({"velocity": velocity, "lamp": torch.ones_like(velocity)})
    ingress = model.ingest(torch.tensor([[2, 4, 8]]), base, read="velocity")
    base = ingress.commit(base)

    # An intervention after ingress keeps the shared context fixed.
    alternative = base.imagine("reverse", velocity=-velocity)

    def predict(state):
        pair = model(state, active=("motion", "lighting"))
        state = pair.commit(state)
        # Drawing needs the path produced by the preceding round.
        return model(state, active=("drawing",)).commit(state)

    left = predict(base)
    right = predict(alternative)
    for address in ("velocity", "context", "path", "glow", "stroke"):
        delta = (left.read(address) - right.read(address)).abs().max().item()
        print(f"{address:>8}   {delta:.6f}")

    assert torch.equal(left.read("glow"), right.read("glow"))
    assert not torch.equal(left.read("stroke"), right.read("stroke"))
    assert right.workspace["stroke"].origin == "imagined"
    assert "stroke" not in base.workspace


if __name__ == "__main__":
    main()
