"""IPOM numerical primitives and explicit-state kernel."""

from .components import (
    GraphTrace,
    NativeStreamBlock,
    NonlinearCapsule,
    RegionalGraph,
    WorkspaceBridges,
)
from .config import CoreConfig, Edge
from .native import CoreOutput, CoreTrace, NativeCore
from .scans import affine_scan_associative, affine_scan_serial, affine_scan_unbound
from .state import CoreState

__all__ = [
    "CoreConfig",
    "CoreOutput",
    "CoreState",
    "CoreTrace",
    "Edge",
    "GraphTrace",
    "NativeCore",
    "NativeStreamBlock",
    "NonlinearCapsule",
    "RegionalGraph",
    "WorkspaceBridges",
    "affine_scan_associative",
    "affine_scan_serial",
    "affine_scan_unbound",
]
