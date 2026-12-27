"""Read timing, capacity, interference and gradients of fast memory."""

import pytest
import torch

from ipom.associative import (
    AssociativeConfig,
    AssociativeState,
    NativeAssociativeMemory,
    delta_update,
)


def inputs(batch=2):
    return (
        torch.linspace(-0.7, 0.9, batch * 16, dtype=torch.float64).reshape(batch, 16),
        torch.linspace(0.6, -0.8, batch * 16, dtype=torch.float64).reshape(batch, 16),
    )


def test_formula_matches_independent_coordinate_sum_and_keeps_inputs():
    matrix = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4) / 30
    key = torch.tensor([[0.2, -0.4, 0.1, 0.3], [-0.1, 0.5, -0.2, 0.1]], dtype=torch.float64)
    value = torch.tensor([[0.8, -0.5, 0.2], [-0.4, 0.3, 0.7]], dtype=torch.float64)
    before = tuple(item.clone() for item in (matrix, key, value))
    result = delta_update(matrix, key, value, alpha=0.1, eta=0.6)
    expected = torch.empty_like(matrix)
    for batch in range(2):
        for row in range(3):
            predicted = sum(
                float(matrix[batch, row, col]) * float(key[batch, col]) for col in range(4)
            )
            for col in range(4):
                expected[batch, row, col] = (
                    0.9 * matrix[batch, row, col]
                    + 0.6 * (value[batch, row] - predicted) * key[batch, col]
                )
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-16)
    for actual, old in zip((matrix, key, value), before, strict=True):
        assert torch.equal(actual, old)
    assert result.data_ptr() != matrix.data_ptr()


def test_orthogonal_keys_store_separately_and_collision_overwrites():
    matrix = torch.zeros((1, 2, 2), dtype=torch.float64)
    k1, k2 = (torch.tensor([value], dtype=torch.float64) for value in ([1.0, 0.0], [0.0, 1.0]))
    v1, v2 = (torch.tensor([value], dtype=torch.float64) for value in ([0.2, -0.7], [-0.9, 0.5]))
    once = delta_update(matrix, k1, v1, alpha=0.0, eta=1.0)
    independent = delta_update(once, k2, v2, alpha=0.0, eta=1.0)
    assert torch.equal(independent @ k1.unsqueeze(-1), v1.unsqueeze(-1))
    assert torch.equal(independent @ k2.unsqueeze(-1), v2.unsqueeze(-1))
    collision = delta_update(once, k1, v2, alpha=0.0, eta=1.0)
    torch.testing.assert_close(collision @ k1.unsqueeze(-1), v2.unsqueeze(-1), rtol=0, atol=2e-16)
    assert not torch.allclose(collision @ k1.unsqueeze(-1), v1.unsqueeze(-1))


def test_homogeneous_transition_is_nonexpansive_and_forgetting_is_explicit():
    key = torch.tensor([[0.2, -0.5, 0.1]], dtype=torch.float64)
    value = torch.zeros((1, 2), dtype=torch.float64)
    matrix = torch.arange(6, dtype=torch.float64).reshape(1, 2, 3)
    result = delta_update(matrix, key, value, alpha=0.1, eta=0.8)
    assert torch.linalg.vector_norm(result) <= 0.9 * torch.linalg.vector_norm(matrix)
    forgotten = delta_update(matrix, torch.zeros_like(key), value, alpha=0.25, eta=0.5)
    assert torch.equal(forgotten, matrix * 0.75)


def test_read_before_write_and_functional_state_has_no_same_step_leak():
    model = NativeAssociativeMemory()
    features, values = inputs()
    state = model.initial_state(2)
    result = model(features, values, state)
    alternate = model(features, -values, state)
    assert torch.equal(result.read, torch.zeros_like(features))
    assert torch.equal(result.read, alternate.read)
    assert not torch.equal(result.state.matrix, alternate.state.matrix)
    assert torch.equal(state.matrix, torch.zeros_like(state.matrix)) and state.steps == 0
    assert result.state.steps == 1
    assert torch.count_nonzero(model.read(features, result.state)).item() > 0
    assert torch.equal(result.state.matrix, model.write(features, values, state).matrix)


def test_keys_values_are_bounded_and_all_parameters_are_real():
    model = NativeAssociativeMemory()
    features, _ = inputs()
    for encoded in (model.encode_key(features), model.encode_query(features)):
        assert bool((encoded.square().sum(-1) < 1).all())
    assert bool((model.encode_value(features).abs() <= 1).all())
    assert sum(param.numel() for param in model.parameters()) == 800
    assert len(list(model.parameters())) == 7
    assert not dict(model.named_buffers())


def test_all_parameters_have_nonzero_gradients_through_future_read():
    model = NativeAssociativeMemory(seed=37)
    features, values = inputs()
    original = {name: value.detach().clone() for name, value in model.state_dict().items()}
    state = model.write(features, values, model.initial_state(2))
    output = model.read(features.flip(1) + 0.1, state)
    loss = (output * torch.linspace(0.3, 1.3, 16, dtype=output.dtype)).sum()
    grads = torch.autograd.grad(loss, tuple(model.parameters()), create_graph=True)
    assert len(grads) == 7
    for grad in grads:
        assert bool(torch.isfinite(grad).all()) and torch.count_nonzero(grad).item() > 0
    for name, actual in model.state_dict().items():
        assert torch.equal(actual, original[name])


def test_delta_gradcheck_and_second_derivatives():
    matrix = (torch.arange(6, dtype=torch.float64).reshape(1, 2, 3) / 10).requires_grad_()
    key = torch.tensor([[0.2, -0.3, 0.1]], dtype=torch.float64, requires_grad=True)
    value = torch.tensor([[0.4, -0.2]], dtype=torch.float64, requires_grad=True)

    def operation(a, k, v):
        return delta_update(a, k, v, alpha=0.1, eta=0.6)

    assert torch.autograd.gradcheck(operation, (matrix, key, value))
    assert torch.autograd.gradgradcheck(operation, (matrix, key, value))


def test_parameter_finite_difference_and_second_derivative_path():
    model = NativeAssociativeMemory(seed=19)
    features, values = inputs(1)

    def objective():
        state = model.write(features, values, model.initial_state())
        return model.read(features.flip(1), state).square().sum()

    loss = objective()
    parameter = model.key_encoder.weight
    derivative = torch.autograd.grad(loss, parameter, create_graph=True)[0]
    second = torch.autograd.grad(derivative.square().sum(), parameter)[0]
    assert bool(torch.isfinite(second).all()) and torch.count_nonzero(second).item() > 0
    index = (2, 3)
    original = float(parameter[index].detach())
    epsilon = 1e-6
    with torch.no_grad():
        parameter[index] = original + epsilon
        upper = float(objective())
        parameter[index] = original - epsilon
        lower = float(objective())
        parameter[index] = original
    assert float(derivative[index].detach()) == pytest.approx(
        (upper - lower) / (2 * epsilon), rel=1e-6, abs=1e-10
    )


def test_model_feature_gradcheck_and_gradgradcheck():
    model = NativeAssociativeMemory(AssociativeConfig(input_width=2, key_width=2, value_width=2))
    features = torch.tensor([[0.1, -0.2]], dtype=torch.float64, requires_grad=True)
    values = torch.tensor([[0.3, 0.5]], dtype=torch.float64, requires_grad=True)

    def operation(x, v):
        state = model.write(x, v, model.initial_state())
        return model.read(x + 0.3, state)

    assert torch.autograd.gradcheck(operation, (features, values))
    assert torch.autograd.gradgradcheck(operation, (features, values))


def test_lifetime_exhaustion_preserves_state_and_does_not_implicitly_reset():
    model = NativeAssociativeMemory(AssociativeConfig(max_writes=2))
    features, values = inputs(1)
    state = model.write(features, values, model.initial_state())
    state = model.write(features, values, state)
    before = state.matrix.clone()
    assert torch.isfinite(model.read(features, state)).all()
    with pytest.raises(ValueError, match="lifetime exhausted"):
        model.write(features, values, state)
    assert torch.equal(state.matrix, before) and state.steps == 2


@pytest.mark.parametrize(
    "change",
    [
        {"alpha": -0.1},
        {"alpha": float("nan")},
        {"eta": 1.0},
        {"eta": -0.1},
        {"input_width": True},
        {"key_width": 65},
        {"value_width": 0},
        {"max_writes": 0},
    ],
)
def test_configuration_rejects_unsafe_rates_and_dimensions(change):
    with pytest.raises(ValueError):
        AssociativeConfig(**change)


@pytest.mark.parametrize("invalid", ["nan", "shape", "dtype", "batch"])
def test_invalid_features_fail_without_state_mutation(invalid):
    model = NativeAssociativeMemory()
    features, values = inputs(1)
    if invalid == "nan":
        features[0, 0] = float("nan")
    elif invalid == "shape":
        features = features[:, :15]
    elif invalid == "dtype":
        features = features.float()
    elif invalid == "batch":
        values = values.expand(2, -1)
    state = model.initial_state()
    with pytest.raises(ValueError):
        model(features, values, state)
    assert torch.count_nonzero(state.matrix) == 0 and state.steps == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("encoder", ["query_encoder", "key_encoder", "value_encoder"])
def test_projection_overflow_is_rejected_before_saturation(dtype, encoder):
    model = NativeAssociativeMemory(dtype=dtype)
    state = model.initial_state()
    signal = torch.zeros(1, model.config.input_width, dtype=dtype)
    signal[0, 0] = torch.finfo(dtype).max

    # A random dot product can remain finite or overflow depending on reduction
    # order. Isolate a single product and check both sides of the boundary.
    with torch.no_grad():
        for layer in (model.query_encoder, model.key_encoder, model.value_encoder):
            layer.weight.zero_()
            layer.bias.zero_()
            layer.weight[0, 0] = 0.5
        valid = model(signal, signal, state)
        assert torch.isfinite(valid.state.matrix).all()
        projection = getattr(model, encoder)
        projection.weight[0, 0] = 2.0
        assert torch.isinf(projection(signal)[0, 0])
        with pytest.raises(ValueError, match=r"encoded .*non-finite"):
            model(signal, signal, state)
    assert torch.count_nonzero(state.matrix) == 0 and state.steps == 0


def test_invalid_matrix_key_value_and_clock_are_rejected():
    model = NativeAssociativeMemory()
    features, _ = inputs(1)
    for state in (
        AssociativeState(torch.ones((1, 16, 8), dtype=torch.float64)),
        AssociativeState(torch.full((1, 16, 8), float("nan"), dtype=torch.float64), 1),
        AssociativeState(torch.zeros((1, 16, 8), dtype=torch.float64), True),
    ):
        with pytest.raises(ValueError):
            model.read(features, state)
    with pytest.raises(ValueError, match="normalization"):
        delta_update(
            torch.zeros((1, 2, 2)), torch.ones((1, 2)), torch.ones((1, 2)), alpha=0.0, eta=1.0
        )
    with pytest.raises(ValueError, match="normalization"):
        delta_update(
            torch.zeros((1, 2, 2)), torch.zeros((1, 2)), torch.full((1, 2), 1.1), alpha=0.0, eta=1.0
        )


def test_constructor_preserves_global_rng_and_same_seed_is_exact():
    before = torch.random.get_rng_state().clone()
    left = NativeAssociativeMemory(seed=13)
    assert torch.equal(torch.random.get_rng_state(), before)
    right = NativeAssociativeMemory(seed=13)
    for name, actual in left.state_dict().items():
        assert torch.equal(actual, right.state_dict()[name])


def test_two_batch_lanes_do_not_mix_associations():
    model = NativeAssociativeMemory()
    features, values = inputs()
    combined = model.write(features, values, model.initial_state(2))
    for index in range(2):
        isolated = model.write(
            features[index : index + 1], values[index : index + 1], model.initial_state()
        )
        torch.testing.assert_close(
            combined.matrix[index : index + 1], isolated.matrix, rtol=0, atol=1e-16
        )
    changed = values.clone()
    changed[1] += 0.7
    alternate = model.write(features, changed, model.initial_state(2))
    assert torch.equal(combined.matrix[0], alternate.matrix[0])


def test_finite_capacity_cannot_encode_arbitrary_exact_exceptions():
    # Three nonorthogonal keys in two coordinates cause observable interference.
    zero = torch.zeros((1, 1, 2), dtype=torch.float64)
    keys = [
        torch.tensor([key], dtype=torch.float64) for key in ([1.0, 0.0], [0.0, 1.0], [0.6, 0.8])
    ]
    state = zero
    for key, scalar in zip(keys, (0.2, -0.4, 0.9), strict=True):
        state = delta_update(
            state, key, torch.tensor([[scalar]], dtype=torch.float64), alpha=0.0, eta=1.0
        )
    predictions = [(state @ key.unsqueeze(-1)).item() for key in keys]
    assert predictions[2] == pytest.approx(0.9)
    assert predictions[0] != pytest.approx(0.2) and predictions[1] != pytest.approx(-0.4)
