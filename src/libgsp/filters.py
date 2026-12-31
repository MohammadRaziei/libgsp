"""Graph filters, by Chebyshev approximation (no eigendecomposition).

The classes live in the extension module ``libgsp.graph``; this module gives them a place of their own::

    from libgsp import filters
    f = filters.GraphFilter(g.laplacian(), filters.Heat(1.5))
    y = f(x)                                             # one kernel
    bank = filters.GraphFilter(g.laplacian(), filters.Meyer(5))
    back = bank.inverse(bank.analysis(x))
"""
from __future__ import annotations

from .graph import (Expwin, FilterShape, GraphFilter, HalfCosine, Heat, Itersine, Meyer, MexicanHat, Papadakis,
                    Simoncelli, Tikhonov, localize)

__all__ = ["Expwin", "HalfCosine", "Papadakis", "Simoncelli", "localize", "FilterShape", "GraphFilter", "Heat", "Itersine", "Meyer", "MexicanHat", "Tikhonov"]
