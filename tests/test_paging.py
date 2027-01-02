from dataclasses import replace
from io import BytesIO

import pytest
import torch

from ipom import (
    Access,
    Allowance,
    Call,
    Change,
    Matcher,
    Page,
    Pager,
    Region,
    Schema,
    Session,
)


def catalog(tmp_path, count=2, size=256, *, carry=False):
    file = tmp_path / "archive"
    with file.open("wb") as f:
        cards = [Page.append(f, torch.tensor([[float(i)]], dtype=torch.double)) for i in (2, 3, 5)]
    s = Schema("length", 1, "m", "world")
    ports = {"x": Access("a", s, readers=("p", "r"), observed=True)}
    for n in ("p", "r"):
        ports[n] = Access("b", s, writers=(n,))
    ports["wrong"] = Access("c", replace(s, unit="km"), writers=("p",))
    job = Session("one", ports, capacity=3)
    job.cite("batch")
    pager = Pager(job, file, Allowance(count, size))
    visited = []

    def register(n, m):
        def callback(f, h, tables):
            visited.append(n)
            value = f["v"] @ tables["base"] @ tables[n]
            tables["base"].zero_()
            if h is not None:
                value = value + h
            return Change({"v": value}, value if carry else None)

        pager.install(
            Region(n, "A", {"v": s}, {"v": s}, requires=("base",), carry=s if carry else None),
            m,
            callback,
        )

    pager.install(
        Region("base", "A", {"v": s}, {"v": s}, support=("batch",)), cards[0], lambda *_: None
    )
    register("p", cards[1])
    register("r", cards[2])
    job.observe("x", torch.ones((1, 1), dtype=torch.double), source="a")
    return job, pager, visited, cards, file


def call(name="p"):
    return Call(name, {"v": "x"}, {"v": name})


@pytest.mark.parametrize("kind", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(1,), (3, 2), (1, 4, 7)])
def test_archive(kind, shape):
    f = BytesIO()
    f.write(b"padding")
    data = torch.arange(84).to(kind)[: torch.Size(shape).numel()].reshape(shape)
    page = Page.append(f, data)
    assert page.offset == 7
    assert page.size == len(f.getvalue()) - 7
    assert torch.equal(page.fetch(f), data)
    with pytest.raises(ValueError):
        replace(page, offset=8).fetch(f)
    with pytest.raises(ValueError):
        replace(page, digest="0" * 64).fetch(f)


@pytest.mark.parametrize(
    "kw",
    [
        dict(offset=-1),
        dict(offset=True),
        dict(shape=()),
        dict(shape=(0,)),
        dict(digest="A" * 64),
        dict(shape=(2**24, 20)),
        dict(kind="int32"),
        dict(shape=(True,)),
    ],
)
def test_broken_cards(kw):
    page = Page.append(BytesIO(), torch.ones(5))
    with pytest.raises(ValueError):
        replace(page, **kw)


@pytest.mark.parametrize(
    "value",
    [
        torch.ones(1, dtype=torch.int64),
        torch.empty(2, 0),
        torch.tensor(0.0),
        None,
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
    ],
)
def test_invalid_tensors(value):
    with pytest.raises(ValueError):
        Page.append(BytesIO(), value)


def test_evict_and_wake(tmp_path):
    job, pager, visits, _cards, _file = catalog(tmp_path)
    assert not pager.resident and not visits
    p, cold = pager.prepare([call()])
    assert p.preview("p").item() == 6
    assert "p" not in job.addresses()
    receipt = p.commit()
    assert cold.active == cold.fetched == receipt.active == (("base", "A"), ("p", "A"))
    assert cold.read_bytes == 48 and cold.held_bytes == 16
    assert cold.reserve_bytes == 112 and not cold.evicted
    q, warm = pager.prepare([call()])
    q.commit()
    assert not warm.fetched and not warm.evicted and not warm.read_bytes
    r, switched = pager.prepare([call("r")])
    r.commit()
    assert job.read("r").item() == 10
    assert switched.evicted == (("p", "A"),)
    assert switched.fetched == (("r", "A"),)
    p2, wake = pager.prepare([call()])
    assert wake.fetched == (("p", "A"),)
    assert p2.preview("p").item() == 6
    assert visits == ["p", "p", "r", "p"]
    pager.clear()
    assert not pager.resident


@pytest.mark.parametrize("count,limit", [(1, 512), (2, 127)])
def test_admit_before_even_opening_the_archive(tmp_path, count, limit):
    job, pager, visits, _, file = catalog(tmp_path, count, limit)
    file.rename(tmp_path / "unavailable")
    before = job.revision
    with pytest.raises(MemoryError):
        pager.prepare([call()])
    assert not pager.resident and not visits and job.revision == before


def test_just_enough(tmp_path):
    _, pager, _, _, _ = catalog(tmp_path, 2, 128)
    _, charge = pager.prepare([call()])
    assert charge.payload_bytes + charge.reserve_bytes == 128


def test_forbidden_and_conflicting(tmp_path):
    job, pager, visits, _, _ = catalog(tmp_path)
    for invalid in ["x", "wrong", "r"]:
        with pytest.raises(PermissionError):
            pager.prepare([Call("p", {"v": "x"}, {"v": invalid})])
    with pytest.raises(ValueError):
        pager.prepare([call(), call()])
    with pytest.raises(RuntimeError):
        job.run(call())
    assert not pager.resident and not visits


def test_stale_and_incompatible_changes(tmp_path):
    job, pager, visits, cards, _ = catalog(tmp_path)
    failed, _ = pager.prepare([call()])
    job.observe("x", torch.ones((1, 1), dtype=torch.double), source="b")
    with pytest.raises(RuntimeError):
        failed.commit()
    p, _ = pager.prepare([call()])
    p.commit()
    current = job.ports["x"].schema
    s = Region("base", "B", {"v": current}, {"v": current})
    assert pager.install(s, cards[0], lambda *_: None, replaces="A") == ("p",)
    assert job.versions() == {"base": "B"} and not pager.resident
    with pytest.raises(KeyError):
        pager.prepare([call()])
    assert len(visits) == 2


def test_revocation_and_branches(tmp_path):
    job, pager, visits, _, _ = catalog(tmp_path)
    branch = job.imagine("test", x=torch.full((1, 1), 4.0, dtype=torch.double))
    other = Session("different", job.ports)
    with pytest.raises(ValueError):
        pager.prepare([call()], branch=other)
    p, _ = pager.prepare([call()], branch=branch)
    p.commit()
    assert branch.read("p").item() == 24 and "p" not in job.addresses()
    job.revoke("batch")
    pager.prune()
    assert not pager.resident
    with pytest.raises(RuntimeError):
        pager.prepare([call()], branch=branch)
    assert visits == ["p"]


def test_carry_is_not_an_evictable_parameter(tmp_path):
    job, pager, _, _, _ = catalog(tmp_path, carry=True)
    for name in ("p", "r", "p"):
        p, _ = pager.prepare([call(name)])
        p.commit()
    assert job.read("p").item() == 12 and job.read("r").item() == 10


def test_bad_payload_does_not_trigger_any_handler(tmp_path):
    job, pager, visits, cards, file = catalog(tmp_path)
    with file.open("r+b") as f:
        f.seek(cards[1].offset + 1)
        f.write(b"?")
    before = job.revision
    with pytest.raises(ValueError):
        pager.prepare([call()])
    assert not visits and before == job.revision and pager.resident == (("base", "A"),)


def test_selection_is_ordered_and_detached():
    a, b = torch.eye(2)
    index = Matcher({"p": a, "r": a, "s": b})
    chosen = index.select(a[None], 2)
    assert chosen.names == ("p", "r") and chosen.scores == (1.0, 1.0)
    a.zero_()
    assert index.select(torch.tensor([[1.0, 0.0]]), 2) == chosen
    assert index.index_bytes == 24


def test_recover_rotated_coordinates():
    data = torch.eye(4, dtype=torch.double)
    seen = data.roll(1, 1)
    fit = Matcher.calibrate(seen, data, penalty=0.01)
    index = Matcher(dict(zip("abcd", data, strict=True)), fit)
    fit.weights.zero_()
    assert index.index_bytes == 256 and index.select(seen[[0, 2]], 2).names == ("a", "c")


@pytest.mark.parametrize("bad", [0, -1, 2, 1.0, True])
def test_bad_count(bad):
    with pytest.raises(ValueError):
        Matcher({"a": torch.ones(2)}).select(torch.ones(1, 2), bad)


@pytest.mark.parametrize(
    "bad",
    [
        torch.ones(3),
        torch.zeros(2, 2),
        torch.ones(2, 3),
        torch.tensor([[float("inf"), 1]]),
        torch.ones(2, 2).double(),
    ],
)
def test_bad_observation(bad):
    with pytest.raises(ValueError):
        Matcher({"a": torch.ones(2)}).select(bad, 1)
