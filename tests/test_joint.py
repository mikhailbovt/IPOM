import pytest
import torch

from ipom import Access, Allowance, Change, Page, Pager, Region, Schema, Session, infer_in_session


def job(tmp_path, available=2):
    s = Schema("value", 1, "ratio", "local")
    names = ("scale", "offset")
    owner = Session(
        "example",
        {
            **{k: Access(k, s, observed=True, readers=names) for k in ("x", "a", "b")},
            **{k: Access(k, s, readers=names, writers=names) for k in ("first", "last")},
        },
    )
    for label, x in zip("xab", (1.0, 2.0, 4.0), strict=True):
        owner.observe(label, torch.tensor([[x]], dtype=torch.double), source=label)
    owner.cite("lesson")
    archive = tmp_path / "file"
    pager = Pager(owner, archive, Allowance(available, 1024))
    log = []

    def function(name):
        def execute(ins, h, weights):
            assert list(weights) == [name]
            log.append(name)
            y = ins["value"] @ weights[name] + ins["action"]
            return Change({"value": y})

        return execute

    with archive.open("wb") as f:
        for tag, mult in zip(names, (3.0, 1.0), strict=True):
            page = Page.append(f, torch.tensor([[mult]], dtype=torch.double))
            pager.install(
                Region(tag, "v1", {"value": s, "action": s}, {"value": s}), page, function(tag)
            )
    options = dict(
        session=owner,
        candidates=[names, names[::-1]],
        initial="x",
        commands=["a", "b"],
        outputs=["first", "last"],
        outcomes=torch.tensor([[9.0]], dtype=torch.double),
        support=("lesson",),
        max_loss=0.01,
        min_margin=0.01,
        budget=4,
        pager=pager,
    )
    return owner, pager, options, log


def test_learn_then_run(tmp_path):
    owner, pager, params, log = job(tmp_path)
    before = owner.revision
    result = infer_in_session(**params)
    assert result.selection.losses == (0.0, 16.0)
    assert result.selection.program.steps == ("scale", "offset")
    assert log == ["scale", "offset", "offset", "scale"]
    assert len(result.traffic) == 4 and [t.read_bytes for t in result.traffic] == [48, 0, 0, 0]
    assert owner.revision == before and owner.addresses() == ("a", "b", "x")
    cursor = result.selection.program.start(owner, "x", ["a", "b"], ["first", "last"], pager=pager)
    assert cursor.traffic is None
    cursor.advance()
    assert owner.read("first").item() == 5 and cursor.remaining == 1
    assert set(cursor.traffic.active) == {("scale", "v1"), ("offset", "v1")}
    cursor.advance()
    assert owner.read("last").item() == 9
    assert owner.explain("last").sources == {"x", "a", "b", "lesson"}
    assert owner.revoke("lesson") == ("first", "last")


@pytest.mark.parametrize("revocation", ["lesson", "offset", "cancel", "observe"])
def test_interrupt(tmp_path, revocation):
    owner, pager, options, _ = job(tmp_path)
    plan = infer_in_session(**options).selection.program
    cursor = plan.start(owner, "x", ["a", "b"], ["first", "last"], pager=pager)
    cursor.advance()
    if revocation == "lesson":
        owner.revoke("lesson")
    elif revocation == "offset":
        owner.retire("offset")
    elif revocation == "cancel":
        cursor.cancel()
    else:
        owner.observe("b", torch.tensor([[5.0]], dtype=torch.double), source="new")
    with pytest.raises(RuntimeError):
        cursor.advance()
    assert "last" not in owner.addresses()


def test_precheck_all_orders(tmp_path):
    owner, pager, params, log = job(tmp_path, 1)
    before = owner.revision
    with pytest.raises(MemoryError):
        infer_in_session(**params)
    assert not log and not pager.resident and owner.revision == before


@pytest.mark.parametrize(
    "bad",
    [
        dict(candidates=[]),
        dict(candidates=[("offset", "scale")]),
        dict(commands=[]),
        dict(candidates=[("scale", "offset")] * 2),
        dict(max_loss=-1.0),
        dict(min_margin=float("nan")),
        dict(budget=3),
        dict(budget=True),
        dict(outputs=["x", "last"]),
        dict(support=("unknown",)),
        dict(outcomes=torch.ones(1, 2)),
        dict(pager="bad"),
    ],
)
def test_reject_invalid_trials(tmp_path, bad):
    owner, pager, params, log = job(tmp_path)
    before = owner.revision
    with pytest.raises(ValueError):
        infer_in_session(**(params | bad))
    assert not log and not pager.resident and owner.revision == before


@pytest.mark.parametrize("target", [0.0, 11.0, 20.0])
def test_uncertainty_does_not_publish(tmp_path, target):
    owner, _pager, params, _log = job(tmp_path)
    params["outcomes"].fill_(target)
    params["max_loss"] = 10.0
    result = infer_in_session(**params)
    assert result.selection.program is None
    assert owner.addresses() == ("a", "b", "x")
