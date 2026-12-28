"""Figures and graph plots.

    from libgsp import plot, spectral
    fig = plot.Figure("PageRank")
    gp = fig.subplot(0).set_view("webgl").graph(graph)
    gp.set_node_size(spectral.pagerank(graph))
    fig.save_html("graph.html")
    plot.serve([fig], port=8085)  # until Ctrl+C

    server = plot.serve([fig], block=False)  # open pages follow later changes, e.g. gp.set_signal(x)
"""
from __future__ import annotations

from .graph import (
    Axis,
    Figure,
    FigureServer,
    GraphPlot,
    LinePlot,
    Plot,
    ScatterPlot,
    SignalStyle,
    StemPlot,
    colormap,
    serve,
)

__all__ = ["Axis", "Figure", "FigureServer", "GraphPlot", "LinePlot", "Plot", "ScatterPlot", "SignalStyle", "StemPlot", "colormap", "serve"]
