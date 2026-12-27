"""Recurrent tensors and the metadata required to resume a partial block."""

from collections.abc import Mapping
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class CoreState:
    stream_states: Tensor
    region_states: Tensor
    block_sum: Tensor
    block_context: Tensor
    block_workspace: Tensor
    token_clock: int = 0
    regional_clock: int = 0
    phase_clock: int = 0
    block_tokens: int = 0
    block_active_regions: tuple[str, ...] = ()

    def named_tensors(self) -> dict[str, Tensor]:
        """Return references; snapshot writers must copy/encode, never mutate them."""
        return {
            name: getattr(self, name)
            for name in (
                "stream_states",
                "region_states",
                "block_sum",
                "block_context",
                "block_workspace",
            )
        }

    def metadata(self) -> dict:
        return {
            "schema_version": 1,
            "token_clock": self.token_clock,
            "regional_clock": self.regional_clock,
            "phase_clock": self.phase_clock,
            "block_tokens": self.block_tokens,
            "block_active_regions": list(self.block_active_regions),
        }

    @classmethod
    def from_tensors(cls, tensors: Mapping[str, Tensor], metadata: Mapping) -> "CoreState":
        tensor_keys = {
            "stream_states",
            "region_states",
            "block_sum",
            "block_context",
            "block_workspace",
        }
        metadata_keys = {
            "schema_version",
            "token_clock",
            "regional_clock",
            "phase_clock",
            "block_tokens",
            "block_active_regions",
        }
        if set(tensors) != tensor_keys or set(metadata) != metadata_keys:
            raise ValueError("unknown or missing core state fields")
        if type(metadata["schema_version"]) is not int or metadata["schema_version"] != 1:
            raise ValueError("unsupported core state schema version")
        for key in ("token_clock", "regional_clock", "phase_clock", "block_tokens"):
            if type(metadata[key]) is not int or metadata[key] < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        active = metadata["block_active_regions"]
        if type(active) is not list or any(type(name) is not str for name in active):
            raise ValueError("block_active_regions must be a list of region names")
        if len(set(active)) != len(active):
            raise ValueError("duplicate active regions in state")
        if any(not isinstance(value, Tensor) for value in tensors.values()):
            raise ValueError("core state tensor entries must be tensors")
        return cls(
            stream_states=tensors["stream_states"],
            region_states=tensors["region_states"],
            block_sum=tensors["block_sum"],
            block_context=tensors["block_context"],
            block_workspace=tensors["block_workspace"],
            token_clock=metadata["token_clock"],
            regional_clock=metadata["regional_clock"],
            phase_clock=metadata["phase_clock"],
            block_tokens=metadata["block_tokens"],
            block_active_regions=tuple(active),
        )
