"""Graph filters, by Chebyshev approximation (no eigendecomposition).

The classes live in the extension module ``libgsp.graph``; this module gives them a place of their own::

    from libgsp import filters
    f = filters.GraphFilter(g.laplacian(), filters.Heat(1.5))
    y = f(x)                                             # one kernel
    bank = filters.GraphFilter(g.laplacian(), filters.Meyer(5))
    back = bank.inverse(bank.analysis(x))
"""
from __future__ import annotations

from .graph import FilterShape, GraphFilter, Heat, Itersine, Meyer, MexicanHat, Tikhonov

__all__ = ["FilterShape", "GraphFilter", "Heat", "Itersine", "Meyer", "MexicanHat", "Tikhonov"]
