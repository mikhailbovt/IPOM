"""Price a measurement without revealing its answer to the caller."""

import torch

from ipom import Reading, SensorModel


def main() -> None:
    # Two possible states and two channels. Each row is P(symbol | state).
    model = SensorModel(
        torch.tensor([[[0.6, 0.4], [0.4, 0.6]], [[0.95, 0.05], [0.05, 0.95]]], dtype=torch.double)
    )
    prior = torch.tensor([[0.5, 0.5], [0.98, 0.02]], dtype=torch.double)
    observed = Reading("microscope-15", 0, torch.tensor([1, 0]), observed=7, received=9, until=14)
    again = Reading("microscope-15", 0, torch.tensor([1, 0]), observed=7, received=10, until=14)
    belief = model.condition(prior, [observed, again], now=10)
    assert belief.active == ("microscope-15",)

    # Two classifications and a third action that explicitly declines to classify.
    losses = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.24, 0.24]], dtype=torch.double)
    plan = model.inquire(belief.probabilities, losses, channel=1, price=0.05)
    print("Buy a second measurement", plan.request.tolist())
    assert plan.request.tolist() == [True, False]

    withdrawn = model.condition(
        prior, [observed, again], now=11, withdrawn=frozenset([observed.root])
    )
    assert not withdrawn.active and torch.equal(withdrawn.probabilities, prior)


if __name__ == "__main__":
    main()
