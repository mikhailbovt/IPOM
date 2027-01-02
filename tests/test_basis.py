from hashlib import sha256

import pytest
import torch

from ipom import BasisLearner, Coordinates, OutsideBasis, ResponseBasis, decode, encode, ridge


def data(seed=187, dtype=torch.double, rank=4):
    g = torch.Generator().manual_seed(seed)

    def sample(*dims):
        return torch.randn(*dims, generator=g, dtype=dtype)

    grid = sample(40, 5)
    shared = torch.cat([grid, grid.cos(), grid.sin()], dim=1)
    span = sample(40, rank)
    calibration = span @ sample(rank, 14)
    lesson = span @ sample(rank, 3)
    return grid, shared, calibration, lesson


def fit(items, **kw):
    args = dict(capacity=4, cutoff=1.0e-5, tolerance=2.0e-5, penalty=0.5)
    return BasisLearner.fit(*items[:3], **(args | kw))


@pytest.mark.parametrize("rank", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_restricted_fit_and_cold_reacquisition(rank, dtype):
    args = data(dtype=dtype, rank=rank)
    grid, train, _, y = args
    school = fit(args)
    service = school.basis
    assert service.rank == rank
    assert service.tensor_bytes == train.size(1) * rank * train.element_size()
    assert school.tensor_bytes == len(train) * rank * train.element_size()
    model = school.acquire(grid, y)
    assert model.values.numel() == rank * 3
    raw = service.to_bytes()
    assert service.identity == sha256(raw).hexdigest()
    basis = ResponseBasis.restore(raw, expected=service.identity)
    saved = school.to_bytes()
    other = BasisLearner.restore(saved, expected=sha256(saved).hexdigest(), basis=basis)
    fresh = other.acquire(grid.clone(), y.clone())
    assert torch.equal(fresh.values, model.values)
    query = data(seed=1913, dtype=dtype)[1].reshape(4, 10, -1)
    dense = ridge(train, y, penalty=0.5, method="qr").weights
    assert torch.equal(service(query, model), basis(query, fresh))
    atol = 2.0e-5 if dtype == torch.float32 else 1.0e-11
    torch.testing.assert_close(basis(query, fresh), query @ dense, rtol=atol, atol=atol)


def test_differentiable_coordinates_and_feature_projection():
    args = data()
    school = fit(args)
    grid, x, _, y = args
    y.requires_grad_()
    query = x[:2].clone().requires_grad_()
    assert torch.autograd.gradcheck(
        lambda q, z: school.basis(q, school.acquire(grid, z)), (query, y), eps=1.0e-7
    )


def test_reject_other_release_and_retained_calibration():
    args = data()
    school = fit(args)
    a = school.basis
    b = fit(data(seed=183)).basis
    coords = school.acquire(args[0], args[3])
    with pytest.raises(ValueError):
        b(args[1], coords)
    with pytest.raises(ValueError):
        a(args[1], Coordinates(a.identity, coords.values[:-1]))
    with pytest.raises(ValueError):
        a(args[1].float(), coords)
    with pytest.raises(ValueError):
        a(args[1][:, :-1], coords)
    side = school.to_bytes()
    with pytest.raises(ValueError):
        BasisLearner.restore(side, expected=sha256(side).hexdigest(), basis=b)
    with pytest.raises(ValueError):
        ResponseBasis.restore(a.to_bytes(), expected=b.identity)
    with pytest.raises(ValueError):
        BasisLearner.restore(side[:-1], expected=sha256(side).hexdigest(), basis=a)


@pytest.mark.parametrize("change", ["order", "columns", "dtype", "noise", "nonfinite"])
def test_different_grid(change):
    args = data()
    school = fit(args)
    x, _, _, y = args
    if change == "order":
        x = x.roll(1, 0)
    elif change == "columns":
        x = x[:, :-1]
    elif change == "dtype":
        x = x.float()
    elif change == "noise":
        x[0, 1] += 1.0e-9
    else:
        x[1, 1] = torch.nan
    with pytest.raises(ValueError):
        school.acquire(x, y)


@pytest.mark.parametrize(
    "kw",
    [
        {"capacity": True},
        {"capacity": 0},
        {"capacity": 1},
        {"capacity": 2.0},
        {"tolerance": True},
        {"tolerance": 0.0},
        {"tolerance": 1.0},
        {"tolerance": float("nan")},
        {"cutoff": 0.0},
        {"cutoff": float("inf")},
        {"cutoff": 1.0},
        {"penalty": 0.0},
    ],
)
def test_refuse_invalid_calibration(kw):
    with pytest.raises(ValueError):
        fit(data(), **kw)


def test_empty_or_uncovered_frame():
    items = list(data())
    items[2].zero_()
    with pytest.raises(OutsideBasis):
        fit(items)
    items[2][0, 0] = 1.0
    items[2][1, 1] = 1.0e-10
    with pytest.raises(OutsideBasis):
        fit(items)


@pytest.mark.parametrize("scale", [1.0, 1.0e-37, 1.0e-120, 1.0e-275])
def test_independent_residuals(scale):
    args = data()
    school = fit(args)
    x, _, _, y = args
    independent = torch.ones_like(x[:, :1]) * scale
    with pytest.raises(OutsideBasis):
        school.acquire(x, torch.cat([y * 1.0e12, independent], 1))
    z = school.acquire(x, torch.zeros_like(y))
    assert not torch.count_nonzero(z.values)


def test_wrong_frame_shape_and_ownership():
    args = data()
    school = fit(args)
    raw = school.to_bytes()
    doc = decode(raw)
    args[2].zero_()
    assert raw == school.to_bytes()
    for frame in [doc["frame"][:-1], doc["frame"].float(), doc["frame"][:, 1:], doc["frame"] * 3]:
        bad = encode({**doc, "frame": frame})
        with pytest.raises(ValueError):
            BasisLearner.restore(bad, expected=sha256(bad).hexdigest(), basis=school.basis)
