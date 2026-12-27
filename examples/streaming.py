"""Resume a partial block from tensors and metadata, with no replay of the prefix."""

from io import BytesIO

import torch

from ipom import CoreConfig, CoreState, NativeCore


@torch.no_grad()
def main() -> None:
    model = NativeCore(seed=42)
    tokens = (torch.arange(67) % model.config.vocab_size).unsqueeze(0)
    port = torch.zeros(1, model.config.workspace_width, dtype=model.dtype)
    active = ("common", "science")

    full = model(tokens, model.initial_state(), port, active, flush=True)
    prefix = model(tokens[:, :13], model.initial_state(), port, active)
    assert prefix.state.block_tokens == 13

    # A real application can use a file instead of this in-memory buffer.
    stream = BytesIO()
    torch.save(
        {
            "config": model.config.to_dict(),
            "weights": model.state_dict(),
            "tensors": prefix.state.named_tensors(),
            "metadata": prefix.state.metadata(),
        },
        stream,
    )

    stream.seek(0)
    saved = torch.load(stream, weights_only=True, map_location="cpu")
    restored = NativeCore(CoreConfig.from_dict(saved["config"]), dtype=port.dtype)
    restored.load_state_dict(saved["weights"])
    state = CoreState.from_tensors(saved["tensors"], saved["metadata"])
    suffix = restored(tokens[:, 13:], state, port, state.block_active_regions, flush=True)

    joined = torch.cat([prefix.logits, suffix.logits], dim=1)
    torch.testing.assert_close(joined, full.logits, atol=2e-12, rtol=2e-11)
    for key, value in suffix.state.named_tensors().items():
        torch.testing.assert_close(value, full.state.named_tensors()[key], atol=2e-12, rtol=2e-11)
    assert suffix.state.metadata() == full.state.metadata()
    print(f"{suffix.state.token_clock} tokens, {suffix.state.regional_clock} regional ticks")


if __name__ == "__main__":
    main()
