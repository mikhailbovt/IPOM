"""Use and release a widened inference kernel, including on failure."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pytest
import torch

import ipom
from ipom._precision import working


def prepare():
    return ipom.Kernel(8, hidden=11, rank=3, seed=159).eval().requires_grad_(False)


@pytest.mark.parametrize("scan", ["serial", "unbound", "associative"])
@pytest.mark.parametrize("size", [1, 9, 33])
@pytest.mark.parametrize("masked", [False, True])
@torch.no_grad()
def test_promote(scan, size, masked):
    k = prepare()
    rng = torch.Generator().manual_seed(43)
    x = torch.randn(4, size, 8, dtype=torch.double, generator=rng)
    h = torch.randn(4, 8, dtype=torch.double, generator=rng)
    valid = torch.rand(4, size, generator=rng) > 0.44 if masked else None
    expected = k(x, valid, h, scan=scan)
    state = ipom.encode(dict(k.weights.items()))
    with k.promote():
        raw = working(k, torch.double)
        assert len(raw) == 10
        assert all(torch.equal(p, k.weights[key].double()) for key, p in raw.items())
        for _ in range(2):
            actual = k(x, valid, h, scan=scan)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
            assert working(k, torch.double) is raw
        assert ipom.encode(dict(k.weights.items())) == state
    assert raw == {} and working(k, torch.double) is None
    assert ipom.encode(dict(k.weights.items())) == state


@pytest.mark.parametrize("mode", ["grad", "train", "learnable", "double", "untracked"])
def test_entry_contract(mode):
    k = prepare()
    if mode == "train":
        k.train()
    if mode == "learnable":
        k.requires_grad_(True)
    if mode == "double":
        k.double()
    if mode == "untracked":
        with torch.inference_mode():
            k = prepare()
    with (
        torch.set_grad_enabled(mode == "grad"),
        pytest.raises((ValueError, RuntimeError)),
        k.promote(),
    ):
        pytest.fail("invalid model")
    assert working(k, torch.double) is None


@pytest.mark.parametrize("action", ["training", "version", "replace", "cast", "ambiguous", "grad"])
@torch.no_grad()
def test_changed(action):
    k = prepare()
    x = torch.randn(1, 1, 8, dtype=torch.double)
    with pytest.raises(RuntimeError), k.promote():
        k(x)
        if action == "training":
            k.train()
        if action == "version":
            k.weights["flow"].add_(1)
        if action == "replace":
            k.weights["flow"] = torch.nn.Parameter(k.weights["flow"].clone(), requires_grad=False)
        if action == "cast":
            k.double()
        if action == "ambiguous":
            k(x.float())
        if action == "grad":
            with torch.enable_grad():
                k(x)
        k(x)
    assert working(k, torch.double) is None


@torch.no_grad()
def test_not_global():
    k, other = prepare(), prepare()
    x = torch.randn(2, 3, 8)
    with k.promote(), ThreadPoolExecutor(max_workers=1) as pool:
        view = working(k, torch.double)
        assert working(other, torch.double) is None
        other(x)
        with pytest.raises(RuntimeError), k.promote():
            pytest.fail("unexpected nested scope")
        assert working(k, torch.double) is view
        assert pool.submit(working, k, torch.double).result() is None
        saved = copy_context()
        assert pool.submit(saved.run, working, k, torch.double).result() is None
    assert saved.run(working, k, torch.double) is None


@torch.no_grad()
def test_unwind():
    k = prepare()
    with pytest.raises(InterruptedError), k.promote():
        copied = copy_context()
        refs = [weakref.ref(p) for p in working(k, torch.double).values()]
        assert all(ref() is not None for ref in refs)
        raise InterruptedError()
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert copied.run(working, k, torch.double) is None
    with k.promote():
        assert len(working(k, torch.double)) == 10


def test_training_after():
    k = prepare()
    x = torch.ones(2, 5, 8, dtype=torch.double, requires_grad=True)
    with torch.no_grad(), k.promote():
        y = k(x)
    k.train().requires_grad_(True)
    a, h = k(x)
    assert torch.equal(h, y.state)
    (a.square().mean() + h.square().mean()).backward()
    assert x.grad is not None and all(p.grad is not None for p in k.parameters())
