"""Graph Fourier transforms.

The classes live in the extension module ``libgsp.graph`` (one binary: the graphs, the signals and the transforms share one copy of
the library); this module only gives them a place of their own::

    from libgsp import graph, spectral
    f = spectral.DenseGraphFourier(g)           # exact; init() does the eigendecomposition
    s = spectral.SparseGraphFourier(g)          # large sparse graphs; the set_...() calls tune it before init()
    info = spectral.FourierInfo()
    xhat = f.forward(x, info)                   # info is filled by the call (it is optional)
"""
from __future__ import annotations

from .graph import (
    DenseGraphFourier,
    FourierInfo,
    FourierMethod,
    GraphFourierTransform,
    ShiftType,
    SparseGraphFourier,
    pagerank,
)

__all__ = [
    "DenseGraphFourier",
    "FourierInfo",
    "FourierMethod",
    "GraphFourierTransform",
    "ShiftType",
    "SparseGraphFourier",
    "pagerank",
]
