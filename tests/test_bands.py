import pytest
import torch

from ipom import DecisionBand, decode, encode


def calibrate(a, b, alpha=0.25):
    return DecisionBand.fit(a, b, image="a" * 64, region="pilot", alpha=alpha, source="bench-A")


def test_max_per_column_quantile_and_restart():
    y = torch.tensor([[0.0, 4.0, 1.0, 4.0, 0.0, 1.0, 9.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    band = calibrate(torch.zeros_like(y), y)
    assert band.radius == 2.0
    assert band.possible(torch.tensor([[1.0, 0.0], [25.0, 17.0]])).tolist() == [
        [True, True],
        [True, False],
    ]
    assert DecisionBand.restore(band.to_bytes(), expected=band.digest) == band
    with pytest.raises(ValueError):
        DecisionBand.restore(band.to_bytes(), expected="f" * 64)
    data = encode(dict(decode(band.to_bytes()), other=True))
    from hashlib import sha256

    with pytest.raises(ValueError):
        DecisionBand.restore(data, expected=sha256(data).hexdigest())


@pytest.mark.parametrize("bad", [0, 0.01, 0.1, 1.0, True, -1.0, None, float("nan")])
def test_too_few_or_impossible(bad):
    with pytest.raises(ValueError):
        calibrate(torch.ones(2, 3), torch.ones(2, 3), bad)


@pytest.mark.parametrize(
    "x",
    [
        None,
        torch.zeros(1, 10),
        torch.zeros(3, 0),
        torch.zeros(2, 3, 1),
        torch.zeros(2, 3).bool(),
        torch.ones(2, 3).to_sparse(),
        torch.ones(2, 3, device="meta"),
        -torch.ones(2, 3),
        torch.full((2, 3), torch.inf),
        torch.full((2, 3), torch.nan),
    ],
)
def test_bad_table(x):
    with pytest.raises(ValueError):
        calibrate(x, x)


def test_matching_layout():
    with pytest.raises(ValueError):
        calibrate(torch.ones(2, 8), torch.ones(3, 8))
    band = calibrate(torch.ones(2, 8), torch.ones(2, 8))
    with pytest.raises(ValueError):
        band.possible(torch.ones(3, 8))
