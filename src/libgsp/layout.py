"""Node layouts.

    import libgsp as gsp
    xyz = gsp.layout.Auto().set_dim(2).compute(g)   # n x 3 Array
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
