"""Operator scope, counterfactuals and synchronous workspace publication."""

from dataclasses import replace

import pytest
import torch

from ipom import IPOM, ModuleSpec, NonlinearCapsule

MOTION = ModuleSpec("motion", "velocity", "path")
LIGHT = ModuleSpec("lighting", "lamp", "glow")
DRAW = ModuleSpec("drawing", "path", "stroke")


def setup_model(*specs, dtype=torch.float64):
    model = IPOM(specs, seed=7, dtype=dtype)
    x = torch.linspace(-1, 1, model.width, dtype=dtype).unsqueeze(0)
    state = model.initial_state({"velocity": x, "lamp": -x})
    ingress = model.ingest(torch.tensor([[2, 4, 8]]), state, read="velocity")
    return model, ingress.commit(state)


def test_shared_kernel_has_one_context_and_distinct_module_parameters():
    before = torch.random.get_rng_state()
    model, state = setup_model(MOTION, LIGHT)
    assert torch.equal(before, torch.random.get_rng_state())
    assert sum(p.numel() for p in model.kernel.parameters()) == 8218
    assert sum(p.numel() for p in model.parameters()) == 8218 + 2 * 12860
    assert state.core.token_clock == 3
    assert state.core.regional_clock == 1
    assert state.workspace["context"].producer == "kernel"
    assert state.workspace["velocity"].origin == "observed"
    assert state.version == 1
    assert sum(t.numel() for t in state.core.named_tensors().values()) == 80
    for unit in state.modules.values():
        tensors = (unit.stream, unit.regions, unit.association.matrix)
        assert [t.numel() for t in tensors] == [16, 32, 128]
    assert all(slot.value.numel() == 16 for slot in state.workspace.values())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_intervention_changes_only_dependent_path_with_context_held_fixed(dtype):
    model, base = setup_model(MOTION, LIGHT, DRAW, dtype=dtype)
    wind = base.imagine("wind", velocity=-base.read("velocity"))
    assert wind.workspace["velocity"].origin == "imagined"
    assert wind.workspace["lamp"] is base.workspace["lamp"]
    assert torch.equal(wind.read("context"), base.read("context"))

    active = ("motion", "lighting")
    left = model(base, active=active).commit(base)
    right = model(wind, active=active).commit(wind)
    assert not torch.equal(left.read("path"), right.read("path"))
    assert torch.equal(left.read("glow"), right.read("glow"))
    assert torch.equal(
        left.modules["lighting"].association.matrix, right.modules["lighting"].association.matrix
    )
    assert left.workspace["glow"].origin == "inferred"
    assert right.workspace["glow"].origin == "imagined"
    assert right.branch == "wind"
    for current in (wind, base):
        assert "path" not in current.workspace
        assert current.modules["motion"].association.steps == 0

    draw_a = model(left, active=("drawing",))
    draw_b = model(right, active=("drawing",))
    assert not torch.equal(draw_a.preview("stroke"), draw_b.preview("stroke"))
    assert draw_b.commit(right).workspace["stroke"].origin == "imagined"
    assert "stroke" not in left.workspace


def test_intervention_before_ingress_can_reach_lighting_through_context():
    model = IPOM([LIGHT], seed=7)
    x = torch.linspace(-1, 1, model.width, dtype=torch.float64)[None, :]
    base = model.initial_state({"velocity": x, "lamp": torch.ones_like(x)})
    tokens = torch.tensor([[2, 4, 8]])

    def ingest(state):
        return model.ingest(tokens, state, read="velocity").commit(state)

    actual = ingest(base)
    early = ingest(base.imagine("early", velocity=-x))
    late = actual.imagine("late", velocity=-x)
    for name in ("velocity", "lamp"):
        assert torch.equal(early.read(name), late.read(name))
    assert not torch.equal(early.read("context"), late.read("context"))

    def glow(state):
        return model(state, active=("lighting",)).preview("glow")

    assert torch.equal(glow(actual), glow(late))
    assert not torch.equal(glow(actual), glow(early))


def test_branch_label_and_slot_names_are_independent():
    model = IPOM([ModuleSpec("motion", "branch", "self")])
    x = torch.ones(1, model.width, dtype=torch.float64)
    base = model.initial_state({"branch": x, "self": x})
    fork = base.imagine("reverse", branch=-x, self=2 * x)
    assert fork.branch == "reverse"
    assert torch.equal(fork.read("branch"), -x)
    assert torch.equal(fork.read("self"), 2 * x)
    assert torch.equal(base.read("branch"), x)
    assert torch.equal(base.read("self"), x)


def test_ingress_and_private_state_publish_together_with_their_writes():
    model, state = setup_model(MOTION, LIGHT)
    pending = model(state, active=("motion",))
    assert state.modules["motion"].association.steps == 0
    assert "path" not in state.workspace
    assert pending.writes == ("path",)
    assert pending.logits is None
    assert pending.traces["motion"].executed_edges == (
        ("common", "reason", "context"),
        ("reason", "common", "result"),
    )
    after = pending.commit(state)
    assert after.version == state.version + 1 == after.workspace["path"].version
    assert after.workspace["path"].producer == "motion"
    assert after.modules["motion"].association.steps == 1
    assert after.modules["lighting"] is state.modules["lighting"]
    assert after.core is state.core
    proposal = model.ingest(torch.tensor([[12, 4]]), after, read="path")
    assert proposal.logits.shape == (1, 2, 64)
    assert proposal.traces["kernel"].regional_ticks == 1
    updated = proposal.commit(after)
    assert after.core.token_clock == 3 and updated.core.token_clock == 5
    assert not torch.equal(updated.read("context"), after.read("context"))


def test_branch_identity_and_stale_commit():
    model, state = setup_model(MOTION)
    other_model, foreign = setup_model(MOTION)
    real = model(state, active=("motion",)).commit(state)
    a = state.imagine("first")
    b = state.imagine("second")
    assert real.version == a.version == b.version
    proposal = model(a, active=("motion",))
    for wrong in (b, real, foreign, state, proposal.commit(a)):
        with pytest.raises(ValueError, match="stale or foreign"):
            proposal.commit(wrong)
    with pytest.raises(ValueError, match="different model"):
        other_model(state, active=("motion",))
    with pytest.raises(ValueError, match="original snapshot"):
        a.imagine("nested")
    with pytest.raises(KeyError):
        proposal.preview("lamp")


def test_read_ports_are_copies_and_absence_is_not_zero():
    model = IPOM([MOTION])
    x = torch.ones((1, model.width), dtype=torch.float64)
    state = model.initial_state({"velocity": x})
    x.zero_()
    state.read("velocity").zero_()
    state.workspace["velocity"].value.zero_()
    assert torch.all(state.read("velocity") == 1)
    with pytest.raises(KeyError):
        state.read("missing")
    with pytest.raises(TypeError):
        state.workspace["new"] = state.workspace["velocity"]
    with pytest.raises(KeyError, match="context"):
        model(state, active=("motion",))
    with pytest.raises(ValueError, match="shape"):
        state.imagine("wrong", velocity=x[:, :-1])
    with pytest.raises(ValueError, match="non-finite"):
        state.imagine("wrong", velocity=x / 0)


def test_only_selected_module_executes_and_later_memory_read_has_gradients():
    model, state = setup_model(MOTION, LIGHT)

    def forbidden(*_):
        pytest.fail("sleeping module ran")

    model.unit("lighting").register_forward_pre_hook(forbidden)
    first = model(state, active=("motion",)).commit(state)
    second = model(first, active=("motion",))
    second.preview("path").square().sum().backward()
    assert all(p.grad is None for p in model.unit("lighting").parameters())
    for name, p in model.unit("motion").memory.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    assert model.kernel.embedding.weight.grad.abs().sum() > 0


def test_module_selection_order_is_unobservable():
    model, state = setup_model(LIGHT, MOTION)
    a = model(state, active=("motion", "lighting"))
    b = model(state, active=("lighting", "motion"))
    assert a.writes == b.writes == ("glow", "path")
    for key in a.writes:
        assert torch.equal(a.preview(key), b.preview(key))
    for key in a.traces:
        assert torch.equal(
            a.commit(state).modules[key].regions, b.commit(state).modules[key].regions
        )


@pytest.mark.parametrize(
    "peer,error",
    [
        (ModuleSpec("other", "lamp", "path"), "write/write"),
        (DRAW, "read/write"),
        (ModuleSpec("other", "lamp", "velocity"), "read/write"),
    ],
)
def test_conflict_rejected_before_any_execution(peer, error):
    model, state = setup_model(MOTION, peer)

    def forbidden(*_):
        pytest.fail("a module ran before the plan was checked")

    for module in model.units.values():
        module.register_forward_pre_hook(forbidden)
    with pytest.raises(ValueError, match=error):
        model(state, active=("motion", peer.name))
    assert all(s.association.steps == 0 for s in state.modules.values())


def test_memory_exhaustion_prevents_partial_advance():
    model, state = setup_model(MOTION, LIGHT)
    lighting = state.modules["lighting"]
    exhausted = replace(lighting, association=replace(lighting.association, steps=256))
    full = replace(state, modules={**state.modules, "lighting": exhausted})
    with pytest.raises(ValueError, match="lifetime exhausted"):
        model(full, active=("motion", "lighting"))
    assert full.modules["motion"].association.steps == 0
    assert model(full, active=("motion",)).commit(full).modules["lighting"] is exhausted


def test_local_replacement_reads_old_value():
    model, state = setup_model(ModuleSpec("motion", "velocity", "velocity"))
    before = state.read("velocity")
    after = model(state, active=("motion",)).commit(state)
    assert torch.equal(state.read("velocity"), before)
    assert not torch.equal(after.read("velocity"), before)
    assert after.workspace["velocity"].origin == "inferred"


@pytest.mark.parametrize("active", [(), ("missing",), ("motion", "motion"), "motion"])
def test_invalid_plans(active):
    model, state = setup_model(MOTION)
    with pytest.raises(ValueError):
        model(state, active=active)


@pytest.mark.parametrize("specs", [(), (MOTION, MOTION), (ModuleSpec("items", "x", "y"),)])
def test_invalid_module_declarations(specs):
    with pytest.raises(ValueError):
        IPOM(specs)


@pytest.mark.parametrize("address", ["read_indices", "write_indices"])
def test_loading_weights_cannot_move_a_capsule(address):
    capsule = NonlinearCapsule(5, (0, 1), (3,))
    weights = {k: v.clone() for k, v in capsule.state_dict().items()}
    weights[address][0] = 2
    with pytest.raises(RuntimeError, match=address):
        capsule.load_state_dict(weights)
    assert capsule.read_indices.tolist() == [0, 1]
    assert capsule.write_indices.tolist() == [3]
