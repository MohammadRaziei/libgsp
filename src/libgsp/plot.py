"""Figures and graph plots.

    from libgsp import plot, spectral
    fig = plot.Figure("PageRank")
    gp = plot.GraphPlot(graph).set_node_size(spectral.pagerank(graph))
    fig.subplot(0).set_view("webgl").plot(gp)
    fig.save_html("graph.html")
"""
from __future__ import annotations

from .graph import Axis, Figure, GraphPlot

__all__ = ["Axis", "Figure", "GraphPlot"]
