"""Node layouts.

    from libgsp import layout
    xyz = layout.Auto().set_dim(2).compute(graph)   # n x 3 Array
"""
from __future__ import annotations

from .graph import (
    Auto,
    Circular,
    ForceAtlas2,
    Layout,
    Radial,
    Random,
    Shell,
    SparseStress,
    Spring,
    Stress,
)

__all__ = [
    "Auto",
    "Circular",
    "ForceAtlas2",
    "Layout",
    "Radial",
    "Random",
    "Shell",
    "SparseStress",
    "Spring",
    "Stress",
]
