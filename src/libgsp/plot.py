"""Figures and graph plots.

    import libgsp as gsp
    fig = gsp.plot.Figure("PageRank")
    gp = fig.subplot(0).set_view("webgl").graph(g)
    gp.set_node_size(gsp.spectral.pagerank(g))
    fig.save_html("graph.html")
    gsp.plot.serve([fig], port=8085)  # until Ctrl+C

    server = gsp.plot.serve([fig], block=False)  # open pages follow later changes, e.g. gp.set_signal(x)
"""
from __future__ import annotations

from .graph import (
    Axis,
    Figure,
    FigureManager,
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

__all__ = ["Axis", "Figure", "FigureManager", "FigureServer", "GraphPlot", "LinePlot", "Plot", "ScatterPlot", "SignalStyle", "StemPlot", "colormap", "serve"]
