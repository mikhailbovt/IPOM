"""A measured index cannot outlive its evidence or silently change producers."""

import gc
import weakref
from dataclasses import replace

import pytest
import torch

from ipom import (
    Access,
    Call,
    Change,
    Driver,
    Kernel,
    Life,
    Matcher,
    MeasuredCatalog,
    Package,
    Region,
    Schema,
    Session,
    SystemImage,
)

X = Schema("drive", 2, "V", "bench")
Y = Schema("spot", 2, "mm", "bench")
TEST = torch.tensor([[1.0, 0.0]], dtype=torch.double)
OUTPUTS = {"a": "from_a", "b": "from_b"}
QUERY = torch.eye(2, dtype=torch.double)
A = Call("a", {"x": "test"}, {"y": "from_a"})
B = Call("b", {"x": "test"}, {"y": "from_b"})


def layout(second=Y):
    return {
        "test": Access("stimulus", X, ("a", "b"), observed=True),
        "aux": Access("auxiliary", X, ("b",), observed=True),
        "from_a": Access("first", Y, writers=("a",)),
        "from_b": Access("second", second, writers=("b",)),
    }


def role(name, output=Y):
    return Region(name, "v1", {"x": X}, {"y": output})


def evaluate(name):
    def emit(x, h):
        return Change({"y": x["x"] if name == "a" else x["x"].flip(-1)})

    return emit


def open_view(second=Y, other=False):
    view = Session("one", layout(second))
    view.install(role("a"), evaluate("a"))
    view.install(role("b", second), evaluate("b"))
    view.observe("test", TEST, source="one")
    view.observe("aux", TEST, source="two")
    view.run(A, replace(B, reads={"x": "aux"}) if other else B)
    return view


def test_bind_and_rank():
    view = open_view()
    names = OUTPUTS.copy()
    cal = Matcher.calibrate(QUERY, QUERY.flip(0), penalty=0.01)
    index = MeasuredCatalog(view, ("test",), names, cal)
    names.clear()
    cal.weights.fill_(0.0)
    assert index.addresses == ("from_a", "from_b")
    assert index.index_bytes == 64
    assert index.assign(QUERY, per_query=2, budget=4).best.names == ("b", "a")
    view.revoke("two")
    assert index.select(TEST, 1).names == ("b",)


@pytest.mark.parametrize("mutation", ["replace", "rerun", "retire", "revoke", "correct"])
def test_stale_after_publication(mutation):
    s = open_view()
    index = MeasuredCatalog(s, ("test",), OUTPUTS)
    if mutation == "replace":
        s.install(replace(role("a"), version="v2"), evaluate("b"), replaces="v1")
        s.run(A)
    elif mutation == "rerun":
        s.run(A)
    elif mutation == "retire":
        s.retire("a")
    elif mutation == "revoke":
        s.revoke("one")
    else:
        s.observe("test", TEST, source="three")
        s.run(A, B)
    with pytest.raises(RuntimeError):
        index.select(TEST, 1)
    with pytest.raises(RuntimeError):
        index.assign(QUERY, per_query=1, budget=4)


@pytest.mark.parametrize(
    ("probes", "responses"),
    [
        ((), OUTPUTS),
        (["test"], OUTPUTS),
        (("test", "test"), OUTPUTS),
        (("test", "aux"), OUTPUTS),
        (("from_a",), OUTPUTS),
        (("test",), {}),
        (("test",), {"a": "from_b", "b": "from_a"}),
        (("test",), {"a": "from_b", "b": "from_b"}),
        (("test",), {"c": "from_b"}),
        (("test",), {"a": "test"}),
    ],
)
def test_reject_wrong_claim(probes, responses):
    with pytest.raises(ValueError):
        MeasuredCatalog(open_view(), probes, responses)


def test_missing_response():
    with pytest.raises(KeyError):
        MeasuredCatalog(open_view(), ("test",), {"a": "missing"})


def test_identity_and_shape_do_not_establish_equivalence():
    for s in (open_view(replace(Y, revision=2)), open_view(other=True)):
        with pytest.raises(ValueError):
            MeasuredCatalog(s, ("test",), OUTPUTS)


def test_real_inputs_only():
    s = open_view()
    with pytest.raises(ValueError):
        MeasuredCatalog(s.imagine("preview"), ("test",), OUTPUTS)


def test_no_workspace_retention():
    s = open_view()
    w = weakref.ref(s)
    index = MeasuredCatalog(s, ("test",), OUTPUTS)
    del s
    gc.collect()
    assert w() is None
    with pytest.raises(RuntimeError):
        index.select(TEST, 1)


@pytest.mark.parametrize("prepared", [False, True])
def test_draft_closes_and_rebuilds(tmp_path, prepared):
    driver = Driver.bind("sample", b"d1", lambda ctx: evaluate(ctx.specification.name))
    model = Kernel(2, dtype=torch.double)
    packages = [Package.kernel(model, "k1")]
    packages.extend(driver.package(role(k), None, assets=("kernel",)) for k in OUTPUTS)
    bundle = SystemImage.create("bench", "v1", packages, layout())

    def exercise(w):
        w.observe("test", TEST, source="stimulus")
        w.run(A, B)
        roster = MeasuredCatalog(w, ("test",), OUTPUTS)
        return {"expected": roster.select(TEST, 1).names == ("a",)}

    db = tmp_path / "home.db"
    with Life(db, owner="one", application="bench", create=True, prepared=prepared) as life:
        stage = life.stage(life.head(), bundle, [driver])
        stage.check(b"check", exercise)
        snapshot = stage.publish("install").stamp
        draft = life.edit(snapshot, image=bundle.digest, drivers=[driver])
        exercise(draft)
        index = MeasuredCatalog(draft, ("test",), OUTPUTS)
        new = draft.commit("measure").stamp
        with pytest.raises(RuntimeError):
            index.select(TEST, 1)
    with Life(db, owner="one", application="bench", prepared=prepared) as life:
        draft = life.edit(new, image=bundle.digest, drivers=[driver])
        fresh = MeasuredCatalog(draft, ("test",), OUTPUTS)
        assert fresh.select(TEST, 1).names == ("a",)
        draft.revoke("stimulus")
        with pytest.raises(RuntimeError):
            fresh.select(TEST, 1)
