"""Causality, synchronous propagation, gradients and numerical parity."""

import json
from dataclasses import replace

import pytest
import torch
from torch.func import functional_call

from ipom.core import (
    CoreConfig,
    CoreState,
    Edge,
    NativeCore,
    NativeStreamBlock,
    NonlinearCapsule,
    RegionalGraph,
    affine_scan_associative,
    affine_scan_serial,
)


def config(**changes):
    return replace(
        CoreConfig(),
        width=8,
        ffn_width=12,
        rank=2,
        workspace_width=6,
        vocab_size=11,
        regional_block=4,
        **changes,
    )


def inputs(model, length=11):
    ids = (torch.arange(length, dtype=torch.int64) % model.config.vocab_size).unsqueeze(0)
    workspace = torch.linspace(
        -0.4, 0.4, model.config.workspace_width, dtype=model.dtype
    ).unsqueeze(0)
    return ids, workspace


@pytest.mark.parametrize(
    "dtype,atol,rtol", [(torch.float64, 2e-14, 2e-13), (torch.float32, 2e-6, 2e-5)]
)
def test_affine_scan_independent_forward_and_first_second_derivatives(dtype, atol, rtol):
    generator = torch.Generator().manual_seed(91)
    a = torch.rand(2, 9, 3, dtype=dtype, generator=generator).requires_grad_()
    b = torch.randn(2, 9, 3, dtype=dtype, generator=generator).requires_grad_()
    s = torch.randn(2, 3, dtype=dtype, generator=generator).requires_grad_()
    serial, last_serial = affine_scan_serial(a, b, s)
    parallel, last_parallel = affine_scan_associative(a, b, s)
    torch.testing.assert_close(serial, parallel, atol=atol, rtol=rtol)
    torch.testing.assert_close(last_serial, last_parallel, atol=atol, rtol=rtol)
    grad_serial = torch.autograd.grad(serial.square().sum(), (a, b, s), create_graph=True)
    grad_parallel = torch.autograd.grad(parallel.square().sum(), (a, b, s), create_graph=True)
    for expected, actual in zip(grad_serial, grad_parallel, strict=True):
        torch.testing.assert_close(expected, actual, atol=atol * 10, rtol=rtol * 10)
    gradgrad_serial = torch.autograd.grad(sum(g.square().sum() for g in grad_serial), (a, b, s))
    gradgrad_parallel = torch.autograd.grad(sum(g.square().sum() for g in grad_parallel), (a, b, s))
    for expected, actual in zip(gradgrad_serial, gradgrad_parallel, strict=True):
        torch.testing.assert_close(expected, actual, atol=atol * 100, rtol=rtol * 100)


def test_affine_scans_gradcheck_and_gradgradcheck():
    a = torch.tensor(
        [[[0.2, 0.3], [0.6, 0.7], [0.8, 0.9]]], dtype=torch.float64, requires_grad=True
    )
    b = torch.tensor(
        [[[0.1, -0.3], [0.4, -0.5], [-0.2, 0.6]]], dtype=torch.float64, requires_grad=True
    )
    s = torch.tensor([[0.2, -0.1]], dtype=torch.float64, requires_grad=True)
    for implementation in (affine_scan_serial, affine_scan_associative):

        def function(aa, bb, ss, scan=implementation):
            return scan(aa, bb, ss)[0]

        assert torch.autograd.gradcheck(function, (a, b, s), atol=1e-6, rtol=1e-4)
        assert torch.autograd.gradgradcheck(function, (a, b, s), atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize(
    "dtype,atol,rtol", [(torch.float64, 2e-12, 2e-11), (torch.float32, 2e-5, 2e-4)]
)
def test_native_full_chunked_and_associative_restore_continuation(dtype, atol, rtol):
    model = NativeCore(config(), seed=42, dtype=dtype)
    ids, workspace = inputs(model, 13)
    state = model.initial_state(1)
    initial_copy = {name: tensor.clone() for name, tensor in state.named_tensors().items()}
    full = model(ids, state, workspace, model.config.region_names, flush=True)
    fast = model(ids, state, workspace, model.config.region_names, flush=True, scan="associative")
    chunked = []
    current = state
    start = 0
    for end in (1, 3, 4, 7, 9, 13):
        result = model(
            ids[:, start:end], current, workspace, model.config.region_names, flush=end == 13
        )
        # Data-only snapshot roundtrip including a partial block.
        current = CoreState.from_tensors(
            {k: v.clone() for k, v in result.state.named_tensors().items()},
            json.loads(json.dumps(result.state.metadata())),
        )
        chunked.append(result.logits)
        start = end
    torch.testing.assert_close(full.logits, torch.cat(chunked, dim=1), atol=atol, rtol=rtol)
    torch.testing.assert_close(full.logits, fast.logits, atol=atol, rtol=rtol)
    for name, expected in full.state.named_tensors().items():
        torch.testing.assert_close(expected, current.named_tensors()[name], atol=atol, rtol=rtol)
        torch.testing.assert_close(expected, fast.state.named_tensors()[name], atol=atol, rtol=rtol)
    assert current.metadata() == full.state.metadata()
    assert full.state.token_clock == 13 and full.state.regional_clock == 4
    for name, old in initial_copy.items():
        assert torch.equal(state.named_tensors()[name], old)


@pytest.mark.parametrize("prefix", [1, 3, 4, 5, 7, 8])
def test_future_token_change_cannot_change_prefix_across_boundaries(prefix):
    model = NativeCore(config(), seed=2)
    ids, workspace = inputs(model)
    changed = ids.clone()
    changed[:, prefix:] = (changed[:, prefix:] + 4) % model.config.vocab_size
    a = model(ids, model.initial_state(1), workspace, model.config.region_names)
    b = model(changed, model.initial_state(1), workspace, model.config.region_names)
    assert torch.equal(a.logits[:, :prefix], b.logits[:, :prefix])


def test_pending_block_freezes_workspace_context_and_requires_safe_phase_coalition():
    model = NativeCore(config(), seed=9)
    ids, workspace = inputs(model, 4)
    partial = model(ids[:, :2], model.initial_state(1), workspace, ("common",))
    normal = model(ids[:, 2:], partial.state, workspace, ("common",))
    changed = model(ids[:, 2:], partial.state, workspace + 100, ("common",))
    assert torch.equal(normal.logits, changed.logits)
    assert torch.equal(normal.state.region_states, changed.state.region_states)
    with pytest.raises(ValueError, match="coalition"):
        model(ids[:, :1], partial.state, workspace, ("common", "code"))
    with pytest.raises(ValueError, match="phase transitions"):
        model(ids[:, :1], partial.state, workspace, ("common",), phase_transition=True)
    flushed = model(ids[:, :0], partial.state, workspace, ("common",), flush=True)
    assert flushed.state.regional_clock == 1 and flushed.state.token_clock == 2
    transitioned = model(ids[:, :1], flushed.state, workspace, ("code",), phase_transition=True)
    assert transitioned.state.phase_clock == 1


def test_regional_messages_are_synchronous_without_undeclared_shortcut():
    c = config(edges=(Edge("common", "code", "forward"), Edge("code", "science", "forward")))
    graph = RegionalGraph(c).double()
    old = torch.zeros(1, 4, c.width, dtype=torch.float64)
    changed = old.clone()
    changed[:, 0] = torch.linspace(-1, 1, c.width, dtype=torch.float64)
    names = c.region_names
    zero = {name: torch.zeros(1, c.width, dtype=torch.float64) for name in names}
    a1, trace = graph(old, zero, {}, names)
    b1, _ = graph(changed, zero, {}, names)
    assert not torch.equal(a1[:, 1], b1[:, 1])
    assert torch.equal(a1[:, 2], b1[:, 2])
    assert torch.equal(a1[:, 3], b1[:, 3])
    a2, _ = graph(a1, zero, {}, names)
    b2, _ = graph(b1, zero, {}, names)
    assert not torch.equal(a2[:, 2], b2[:, 2])
    assert trace.executed_edges == (("common", "code", "forward"), ("code", "science", "forward"))


def test_inactive_regions_are_never_evaluated_and_frozen_and_have_no_gradients():
    model = NativeCore(config(), seed=3)
    ids, workspace = inputs(model, 5)
    state = model.initial_state(1)

    def forbidden(*_):
        raise AssertionError("inactive parameter component evaluated")

    handles = []
    for name in ("code", "science", "visual"):
        for module in (
            model.graph.cells[name],
            model.graph.cells[name].output_port,
            model.bridges.inputs[name],
            model.bridges.outputs[name],
        ):
            handles.append(module.register_forward_pre_hook(forbidden))
    result = model(ids, state, workspace, ("common",), flush=True)
    for handle in handles:
        handle.remove()
    assert torch.equal(state.region_states[:, 1:], result.state.region_states[:, 1:])
    assert all(not step.executed_edges for step in result.trace.graph_steps)
    loss = result.logits.square().mean() + result.workspace_proposals["common"].square().mean()
    loss.backward()
    for name, parameter in model.named_parameters():
        if any(f".{region}." in name for region in ("code", "science", "visual")):
            assert parameter.grad is None


def test_native_every_parameter_path_and_selected_second_derivative_are_real():
    model = NativeCore(config(), seed=77)
    ids, workspace = inputs(model, 9)
    workspace = workspace.requires_grad_()
    result = model(ids, model.initial_state(1), workspace, model.config.region_names, flush=True)
    loss = result.logits.square().mean() + sum(
        v.square().mean() for v in result.workspace_proposals.values()
    )
    named = (*model.named_parameters(), ("workspace", workspace))
    gradients = torch.autograd.grad(loss, [p for _, p in named], create_graph=True)
    for (name, _), gradient in zip(named, gradients, strict=True):
        assert torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient) > 0, name
    second = torch.autograd.grad(gradients[-1].square().sum(), workspace)[0]
    assert torch.isfinite(second).all() and torch.count_nonzero(second) > 0


def test_native_workspace_and_weight_derivative_matches_finite_difference():
    model = NativeCore(config(), seed=81)
    ids, workspace = inputs(model, 5)
    workspace.requires_grad_()
    state = model.initial_state(1)

    def value(w, parameters=None):
        args = (ids, state, w, model.config.region_names)
        result = (
            model(*args, flush=True)
            if parameters is None
            else functional_call(model, parameters, args, {"flush": True})
        )
        return result.logits.square().mean() + sum(
            v.square().mean() for v in result.workspace_proposals.values()
        )

    parameter_name = "stream.0.a_down.weight"
    parameter = dict(model.named_parameters())[parameter_name]
    w_grad, p_grad = torch.autograd.grad(value(workspace), (workspace, parameter))
    epsilon = 1e-5
    w_delta = torch.zeros_like(workspace)
    w_delta[0, 2] = epsilon
    finite_workspace = (value(workspace + w_delta) - value(workspace - w_delta)) / (2 * epsilon)
    torch.testing.assert_close(w_grad[0, 2], finite_workspace, atol=2e-7, rtol=2e-5)
    p_delta = torch.zeros_like(parameter)
    p_delta[0, 1] = epsilon
    finite_parameter = (
        value(workspace, {parameter_name: parameter + p_delta})
        - value(workspace, {parameter_name: parameter - p_delta})
    ) / (2 * epsilon)
    torch.testing.assert_close(p_grad[0, 1], finite_parameter, atol=2e-7, rtol=2e-5)


def test_stream_gradgradcheck_through_norm_swiglu_and_low_rank_maps():
    block = NativeStreamBlock(config()).double()
    generator = torch.Generator().manual_seed(14)
    x = torch.randn(1, 2, 8, generator=generator, dtype=torch.float64, requires_grad=True)
    c = torch.randn(1, 8, generator=generator, dtype=torch.float64, requires_grad=True)
    state = torch.randn(1, 8, generator=generator, dtype=torch.float64, requires_grad=True)

    def function(xx, cc, ss):
        return block(xx, cc, ss, scan="associative")[0]

    assert torch.autograd.gradcheck(function, (x, c, state), atol=2e-6, rtol=2e-4, fast_mode=True)
    assert torch.autograd.gradgradcheck(
        function, (x, c, state), atol=2e-6, rtol=2e-4, fast_mode=True
    )


def test_capsule_writes_exactly_declared_coordinates_with_real_nonlinear_gradients():
    capsule = NonlinearCapsule(7, (0, 3, 5), (2, 4), hidden=4).double()
    x = torch.tensor(
        [[1.0, -0.0, 2.0, 3.0, -4.0, 6.0, 1e100]], dtype=torch.float64, requires_grad=True
    )
    result = capsule(x)
    assert torch.equal(
        result[:, [0, 1, 3, 5, 6]].view(torch.int64), x[:, [0, 1, 3, 5, 6]].view(torch.int64)
    )
    assert not torch.equal(result[:, [2, 4]], x[:, [2, 4]])
    derivative = torch.autograd.grad(result[:, [2, 4]].sum(), x, create_graph=True)[0]
    assert torch.count_nonzero(derivative[:, [0, 3, 5]]) == 3
    assert torch.count_nonzero(derivative[:, [1, 2, 4, 6]]) == 0
    assert torch.isfinite(torch.autograd.grad(derivative.sum(), x)[0]).all()
    with pytest.raises(ValueError, match="unique"):
        NonlinearCapsule(7, (0, 1), (2, 2))


def test_parameter_ledger_tied_head_and_initialization_rng_are_exact():
    before = torch.random.get_rng_state().clone()
    model = NativeCore(seed=112)
    assert torch.equal(before, torch.random.get_rng_state())
    duplicate = NativeCore(seed=112)
    for first, second in zip(model.parameters(), duplicate.parameters(), strict=True):
        assert torch.equal(first, second)
    ledger = model.parameter_ledger()
    assert ledger["total"] == 92248
    assert ledger["total"] == sum(p.numel() for p in model.parameters())
    assert ledger["total"] == sum(ledger["groups"].values())
    assert len(ledger["parameters"]) == len({id(p) for p in model.parameters()})
    assert ledger["reserved_parameters"] == 0 and ledger["tied_head"] == "embedding.weight"
    assert (
        len(
            [
                row
                for row in ledger["parameters"]
                if row["shape"] == [64, 32] and row["name"].startswith("embedding")
            ]
        )
        == 1
    )
    assert CoreConfig.from_dict(json.loads(json.dumps(model.config.to_dict()))) == model.config


@pytest.mark.parametrize("field", ["workspace", "stream_states", "region_states", "block_context"])
def test_nonfinite_state_or_input_rejected(field):
    model = NativeCore(config())
    ids, workspace = inputs(model, 1)
    state = model.initial_state(1)
    if field == "workspace":
        workspace[0, 0] = float("nan")
    else:
        value = getattr(state, field).clone()
        value.reshape(-1)[0] = float("inf")
        state = replace(state, **{field: value})
    with pytest.raises(ValueError, match="non-finite"):
        model(ids, state, workspace, ("common",))


def test_strict_shapes_types_config_and_metadata_rejected():
    model = NativeCore(config())
    ids, workspace = inputs(model, 1)
    state = model.initial_state(1)
    with pytest.raises(ValueError, match="dtype/device"):
        model(ids, state, workspace.float(), ("common",))
    with pytest.raises(ValueError, match="int64"):
        model(ids.float(), state, workspace, ("common",))
    with pytest.raises(ValueError, match="token ID"):
        model(ids + 100, state, workspace, ("common",))
    with pytest.raises(ValueError, match="unknown or duplicate"):
        model(ids, state, workspace, ("common", "common"))
    with pytest.raises(ValueError, match="nonnegative integer"):
        model(ids, replace(state, token_clock=True), workspace, ("common",))
    with pytest.raises(ValueError, match="schema version"):
        CoreState.from_tensors(state.named_tensors(), {**state.metadata(), "schema_version": 2})
    with pytest.raises(ValueError, match="unknown or missing"):
        CoreState.from_tensors(state.named_tensors(), {**state.metadata(), "secret": 1})
    with pytest.raises(ValueError, match="exactly"):
        CoreConfig.from_dict({**model.config.to_dict(), "backbone": "other"})


def test_regional_state_is_causally_used_after_completed_block():
    model = NativeCore(config(), seed=33)
    ids, workspace = inputs(model, 8)
    first = model(ids[:, :4], model.initial_state(1), workspace, model.config.region_names)
    intact = model(ids[:, 4:], first.state, workspace, model.config.region_names)
    modified = replace(first.state, region_states=first.state.region_states + 0.2)
    intervention = model(ids[:, 4:], modified, workspace, model.config.region_names)
    assert not torch.allclose(intact.logits, intervention.logits, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize(
    "dtype,atol,rtol", [(torch.float64, 2e-12, 2e-11), (torch.float32, 2e-5, 2e-4)]
)
def test_default_block_forward_parity(dtype, atol, rtol):
    model = NativeCore(seed=42, dtype=dtype)
    ids, workspace = inputs(model, 67)
    initial = model.initial_state(1)
    expected = model(ids, initial, workspace, model.config.region_names, flush=True)
    fast = model(ids, initial, workspace, model.config.region_names, flush=True, scan="associative")
    state, parts, start = initial, [], 0
    for end in (1, 17, 31, 32, 39, 67):
        result = model(
            ids[:, start:end], state, workspace, model.config.region_names, flush=end == 67
        )
        state, start = result.state, end
        parts.append(result.logits)
    torch.testing.assert_close(expected.logits, fast.logits, atol=atol, rtol=rtol)
    torch.testing.assert_close(expected.logits, torch.cat(parts, dim=1), atol=atol, rtol=rtol)
    torch.testing.assert_close(
        expected.state.region_states, state.region_states, atol=atol, rtol=rtol
    )
    assert expected.state.regional_clock == state.regional_clock == 3


def test_regional_input_validation_cannot_be_shadowed_by_event_key():
    graph = RegionalGraph(config()).double()
    state = torch.zeros(1, 4, 8, dtype=torch.float64)
    with pytest.raises(ValueError, match="shape"):
        graph(
            state,
            {"common": torch.zeros(1, 1, dtype=torch.float64)},
            {"common": torch.zeros(1, 8, dtype=torch.float64)},
            ("common",),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"regional_clock": 1},
        {"token_clock": 8, "regional_clock": 1},
    ],
)
def test_regional_clock_must_match_number_of_completed_tokens(changes):
    model = NativeCore(config())
    ids, workspace = inputs(model, 3)
    partial = model(ids, model.initial_state(1), workspace, ("common",))
    invalid = replace(partial.state, **changes)
    with pytest.raises(ValueError, match="completed token count"):
        model.validate_state(invalid, 1)
