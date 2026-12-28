"""Graph learning.

    from libgsp import learning
    g = learning.learn_graph(points, k=5, knn=10)
"""
from __future__ import annotations

from .graph import learn_graph

__all__ = ["learn_graph"]
