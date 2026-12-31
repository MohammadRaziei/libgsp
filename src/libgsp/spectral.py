"""Graph Fourier transforms.

The classes live in the extension module ``libgsp.graph`` (one binary: the graphs, the signals and the transforms share one copy of
the library); this module only gives them a place of their own::

    import libgsp as gsp
    f = gsp.spectral.DenseGraphFourier(g)           # exact; init() does the eigendecomposition
    s = gsp.spectral.SparseGraphFourier(g)          # large sparse graphs; the set_...() calls tune it before init()
    xhat = s.forward(x)
    s.method, s.complete                        # properties of the transform
"""
from __future__ import annotations

from .graph import (
    DenseGraphFourier,
    FourierMethod,
    GraphFourierTransform,
    ShiftType,
    SparseGraphFourier,
    laplacian_eigenmaps,
    modulate,
    pagerank,
)

__all__ = [
    "DenseGraphFourier",
    "FourierMethod",
    "GraphFourierTransform",
    "ShiftType",
    "SparseGraphFourier",
    "laplacian_eigenmaps",
    "modulate",
    "pagerank",
]
