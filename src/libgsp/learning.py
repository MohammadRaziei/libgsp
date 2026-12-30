"""Graph learning.

    import libgsp as gsp
    g = gsp.learning.learn_graph(points, k=5, knn=10)
    f = gsp.spectral.SparseGraphFourier(g.to_sparse())
    score = gsp.learning.tcer(f, signals)                # signals: num_nodes x num_signals
    ratio = gsp.learning.stationarity_ratio(f, signals)
"""
from __future__ import annotations

from .graph import learn_graph, stationarity_ratio, tcer

__all__ = ["learn_graph", "stationarity_ratio", "tcer"]
