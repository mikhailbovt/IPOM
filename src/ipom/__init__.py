"""IPOM — Intervention-Preserving Operator Memory."""

from .associative import AssociativeConfig, AssociativeState, NativeAssociativeMemory, delta_update
from .core import CoreConfig, CoreState, Edge, NativeCore, NonlinearCapsule
from .model import IPOM
from .workspace import IPOMState, ModuleSpec, Proposal, Slot

__all__ = [
    "IPOM",
    "AssociativeConfig",
    "AssociativeState",
    "CoreConfig",
    "CoreState",
    "Edge",
    "IPOMState",
    "ModuleSpec",
    "NativeAssociativeMemory",
    "NativeCore",
    "NonlinearCapsule",
    "Proposal",
    "Slot",
    "delta_update",
]
