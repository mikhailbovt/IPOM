"""Learn a dependence that is invisible to each individual sensor."""

from hashlib import sha256

import torch

from ipom import SensorModel, SensorPanel, choose_update


def main() -> None:
    torch.set_num_threads(1)
    base = SensorModel(torch.full((2, 2, 2), 0.5, dtype=torch.double))
    labels = torch.tensor([0, 0, 1, 1]).repeat(10)
    observations = torch.tensor([[0, 0], [1, 1], [0, 1], [1, 0]]).repeat(10, 1)
    granted = frozenset([0, 1])
    hypotheses = [SensorPanel(base)] + [
        SensorPanel.fit(base, labels, observations, groups=g, allowed=granted, strength=2.0)
        for g in [((0,), (1,)), ((0, 1),)]
    ]
    # All four outcomes exhaust the validation population of this toy system.
    validation = torch.tensor([[1, 0], [0, 0], [0, 1], [1, 1]])
    expected = torch.tensor([1, 0, 1, 0])
    loss = torch.stack(
        [-p.log_likelihood(validation)[torch.arange(4), expected] for p in hypotheses]
    )
    # Old single-channel predictions are protected on this symmetric example.
    prior = torch.full((4, 2), 0.5, dtype=torch.double)
    present = torch.tensor([[True, False]]).expand(4, 2)
    old = torch.stack(
        [
            (p.condition(prior, validation, present=present) - prior).abs().amax(1)
            for p in hypotheses
        ]
    )
    choice = choose_update(
        loss, old, [0.0, 0.01, 0.02], minimum=0.1, separation=0.05, max_harm=1e-12
    )
    assert choice.index == 2 and choice.reason == "selected"

    raw = hypotheses[choice.index].to_bytes()
    pin = sha256(raw).hexdigest()
    current = SensorPanel.restore(base, raw, expected=pin, allowed=granted)
    answer = current.condition(prior, validation).argmax(1)
    print("Selected joint group", current.groups)
    print("Classifications", answer.tolist())
    assert torch.equal(answer, expected)


if __name__ == "__main__":
    main()
