from dataclasses import replace

import pytest
import torch

import ipom
from ipom.core.scans import affine_scan_unbound


def enter(x, page, deps):
    a = x["point"] @ page
    # This reduction is over the batch of one member only.
    y = a - a.mean(0, keepdim=True) / 4 + deps["base"]
    return torch.stack([a, y], 1), torch.stack([a[:, 0] > -2, y[:, 1] > 0], 1)


def leave(y, page, deps):
    return {"result": (y[:, -1] - deps["base"]) @ page.T}


def make(
    tmp_path,
    *,
    dtype=torch.double,
    inlet=enter,
    outlet=leave,
    backend="unbound",
    budget=3,
    count=3,
    width=3,
):
    def schema(q, n):
        return ipom.Schema(q, n, "point", "test", dtype=dtype)

    point, response, hidden = schema("point", 2), schema("out", 2), schema("h", 2 * width)
    names = ("east", "west")
    ports = {}
    for n in names:
        ports[n] = ipom.Access(n, response, writers=(n,))
        ports["in" + n] = ipom.Access(n, point, readers=(n,), observed=True)
    s = ipom.Session("group", ports, batch=count, capacity=3)
    k = ipom.KernelStack(width, 2, dtype=dtype, seed=422).regional().eval().requires_grad_(False)
    group = ipom.StreamGroup(k, inlet, outlet, 2, scan=backend)
    archive = tmp_path / "table"
    p = ipom.Pager(s, archive, ipom.Allowance(budget, 8192))
    cards, spec, calls = {}, {}, []
    rng = torch.Generator().manual_seed(457)
    with archive.open("wb") as f:
        s.cite("kernel")
        base = ipom.Region("base", "1", {"point": point}, {"result": response}, support=("kernel",))
        p.install(base, ipom.Page.append(f, torch.ones(width, dtype=dtype)), lambda *_: None)
        for name in names:
            s.cite("rules" + name)
            spec[name] = ipom.Region(
                name,
                "1",
                base.reads,
                base.writes,
                requires=("base",),
                support=("rules" + name,),
                carry=hidden,
            )
            cards[name] = ipom.Page.append(f, torch.randn(2, width, generator=rng, dtype=dtype))
            p.install(spec[name], cards[name], group.member(name))
            address = "in" + name
            s.observe(address, torch.randn(count, 2, generator=rng, dtype=dtype), source=address)
            calls.append(ipom.Call(name, {"point": address}, {"result": name}))
    return s, p, group, calls, spec, cards


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("backend", ["serial", "unbound", "associative"])
@pytest.mark.parametrize("count", [1, 3])
def test_preserve_state_reads_and_axis(tmp_path, dtype, backend, count):
    old, a, _, calls, _, _ = make(tmp_path, dtype=dtype, backend=backend, count=count)
    new, b, _, _, _, _ = make(tmp_path, dtype=dtype, backend=backend, count=count)
    for chosen in (calls[:1], calls[::-1], calls, calls[1:], calls):
        slow, first = a.prepare(chosen)
        fast, second = b.prepare_group(chosen, max_rows=2 * count)
        assert first.active == second.active
        assert first.read_bytes == second.read_bytes
        assert first.fetched == second.fetched
        for c in chosen:
            torch.testing.assert_close(slow.preview(c.region), fast.preview(c.region))
        assert slow.commit() == fast.commit()
        assert old.addresses() == new.addresses()
        for key in old.addresses():
            torch.testing.assert_close(old.read(key), new.read(key))
            assert old.explain(key) == new.explain(key)
        for key in old._private:
            torch.testing.assert_close(old._private[key].value, new._private[key].value)
            assert old._private[key].lineage == new._private[key].lineage
    assert new.explain("west").sources == {"kernel", "ruleswest", "inwest"}
    assert new.explain("east").sources == {"kernel", "ruleseast", "ineast"}


def test_only_dependent_slots_and_private_state_are_removed(tmp_path):
    s, p, group, calls, specs, cards = make(tmp_path)
    p.prepare_group(calls, max_rows=6)[0].commit()
    west = s._private["west"]
    assert p.install(
        replace(specs["east"], version="2"), cards["west"], group.member("east"), replaces="1"
    ) == ("east",)
    assert set(s._private) == {"west"} and s._private["west"] is west
    p.prepare_group(calls, max_rows=6)[0].commit()
    assert ("east", "2") in s.explain("east").mechanisms
    assert s.revoke("kernel") == ("east", "west")
    p.prune()
    assert not s._private and not s.versions() and not p.resident


def test_local_replacement_does_not_modify_neighbor(tmp_path):
    s, p, _, calls, _, _ = make(tmp_path)
    first = s.imagine("first")
    other = s.imagine("modified", ineast=s.read("ineast") + 2.0)
    for view in (first, other):
        p.prepare_group(calls, branch=view, max_rows=6)[0].commit()
        assert view.explain("east").origin == "imagined"
    assert torch.equal(first.read("west"), other.read("west"))
    assert not torch.equal(first.read("east"), other.read("east"))
    first.cancel()
    other.cancel()
    assert not s._private and s.addresses() == ("ineast", "inwest")


def test_stale_and_conflicting_rounds(tmp_path):
    s, p, _, calls, _, _ = make(tmp_path)
    before = s.revision
    proposal, _ = p.prepare_group(calls, max_rows=6)
    s.cite("another")
    with pytest.raises(RuntimeError):
        proposal.commit()
    assert not s._private and s.revision == before + 1
    assert s.addresses() == ("ineast", "inwest")
    with pytest.raises(ValueError):
        p.prepare_group(calls + calls[:1], max_rows=9)


@pytest.mark.parametrize("count", [1, 4, True, -1, None, 1.5])
def test_group_bound_checked_before_archive(tmp_path, count):
    s, p, _, calls, _, _ = make(tmp_path)
    with pytest.raises(ValueError):
        p.prepare_group(calls, max_rows=count)
    assert not p.resident and not s._private


@pytest.mark.parametrize("issue", ["read", "write", "history", "capacity", "family", "requires"])
def test_contract_rejection_does_not_wake_pages(tmp_path, issue):
    s, p, group, calls, specs, cards = make(tmp_path, budget=2 if issue == "capacity" else 3)
    if issue == "history":
        calls[1] = replace(calls[1], resume_from=("inwest",))
    if issue == "read":
        calls[1] = replace(calls[1], reads={"point": "ineast"})
    if issue == "write":
        calls[1] = replace(calls[1], writes={"result": "east"})
    if issue in ("family", "requires"):
        spec = replace(specs["west"], version="2")
        if issue == "requires":
            spec = replace(spec, requires=())
        else:
            group = replace(group, scan="serial")
        p.install(spec, cards["west"], group.member("west"), replaces="1")
    error = {
        "read": PermissionError,
        "write": PermissionError,
        "history": ipom.MissingContext,
        "capacity": MemoryError,
    }.get(issue, ValueError)
    with pytest.raises(error):
        p.prepare_group(calls, max_rows=6)
    assert not p.resident and not s._private


@pytest.mark.parametrize("fault", ["nan", "wrong", "carry", "mask", "discarded", "poison"])
def test_failed_round_never_partially_publishes(tmp_path, fault):
    def adapt(x, page, deps):
        y, mask = enter(x, page, deps)
        if fault == "carry":
            return y[:, :, :1], mask
        if fault == "mask":
            return y, mask.float()
        if fault == "poison":
            return y * float("inf"), mask
        return y, mask

    def reply(y, page, deps):
        if fault == "discarded":
            a = torch.full_like(y, float("inf"))
            affine_scan_unbound(a, y, y[:, 0])
        if fault == "nan":
            return {"result": y[:, 0, :2] * float("nan")}
        if fault == "wrong":
            return {"bad": y[:, 0]}
        return leave(y, page, deps)

    s, p, _, calls, _, _ = make(tmp_path, inlet=adapt, outlet=reply)
    before = s.revision
    with pytest.raises(ValueError):
        p.prepare_group(calls, max_rows=6)
    assert s.revision == before and not s._private and not p._leases
    assert s.addresses() == ("ineast", "inwest")


def test_changed_kernel_and_incorrect_owner(tmp_path):
    s, p, group, calls, specs, cards = make(tmp_path)
    with pytest.raises(ValueError):
        p.install(
            replace(specs["east"], version="2"), cards["west"], group.member("west"), replaces="1"
        )
    with pytest.raises(ValueError):
        p.install(
            replace(specs["east"], version="2", carry=None),
            cards["east"],
            group.member("east"),
            replaces="1",
        )
    with torch.no_grad():
        next(group.stack.parameters()).add_(1.0)
    with pytest.raises(RuntimeError):
        p.prepare_group(calls, max_rows=6)
    assert not p.resident and not s._private


def test_frozen_stack_required():
    k = ipom.KernelStack(3, 2).regional()
    with pytest.raises(ValueError):
        ipom.StreamGroup(k, enter, leave, 2)
    with pytest.raises(ValueError):
        ipom.StreamGroup(k.eval(), enter, leave, 2)
    with pytest.raises(ValueError):
        ipom.StreamGroup(k.requires_grad_(False), enter, leave, 0)
