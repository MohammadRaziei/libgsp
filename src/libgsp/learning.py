"""Graph learning.

    from libgsp import learning
    g = learning.learn_graph(points, k=5, knn=10)
    f = spectral.DenseGraphFourier(g.to_sparse()); f.init()
    score = learning.tcer(f.basis, signals)     # signals: num_nodes x num_signals
"""
from __future__ import annotations

from .graph import learn_graph, tcer

__all__ = ["learn_graph", "tcer"]
