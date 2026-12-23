"""Figures and graph plots.

    from libgsp import plot, spectral
    fig = plot.Figure("PageRank")
    gp = fig.subplot(0).set_view("webgl").graph(graph)
    gp.set_node_size(spectral.pagerank(graph))
    fig.save_html("graph.html")
"""
from __future__ import annotations

from .graph import Axis, Figure, GraphPlot, LinePlot, Plot, ScatterPlot, StemPlot

__all__ = ["Axis", "Figure", "GraphPlot", "LinePlot", "Plot", "ScatterPlot", "StemPlot"]
