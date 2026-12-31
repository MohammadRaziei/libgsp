"""Two figures that show the panel of the figure pages: line and stem plots, and a graph in SVG and in WebGL.

    python demo_figures.py                           # serves on http://127.0.0.1:8080 until Ctrl+C
    python demo_figures.py --port 8085
    python demo_figures.py --save out/               # writes signals.html and graphs.html instead
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from libgsp import graph, plot, spectral


def signals_figure() -> plot.Figure:
    figure = plot.Figure("Signals on a ring")
    figure.set_subplot(1, 2)
    n = list(range(30))

    axis = figure.subplot(0)
    axis.set_title("Line").set_x_label("n").set_y_label("x[n]")
    axis.line(n, [math.sin(i / 4) for i in n]).set_label("sin")
    axis.line(n, [math.cos(i / 4) for i in n]).set_label("cos")

    axis = figure.subplot(1)
    axis.set_title("Stem")
    axis.stem(n, [math.exp(-i / 8) for i in n])
    return figure


def graphs_figure() -> plot.Figure:
    figure = plot.Figure("PageRank, 2D and 3D")
    figure.set_subplot(1, 2)

    sensor = graph.Sensor(60).build()
    axis = figure.subplot(0)
    axis.set_title("SVG")
    axis.graph(sensor).set_signal(spectral.pagerank(sensor))

    axis = figure.subplot(1)
    axis.set_title("WebGL")
    axis.set_view("webgl").graph(graph.Torus(8, 16).build()).set_node_size(6)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--save", type=Path, help="write the pages into this folder instead of serving them")
    args = parser.parse_args()

    figures = {"signals": signals_figure(), "graphs": graphs_figure()}
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.save_html(str(args.save / f"{name}.html"))
        return
    sys.stdout.write(f"http://127.0.0.1:{args.port}  (Ctrl+C stops)\n")
    sys.stdout.flush()
    plot.serve(list(figures.values()), port=args.port)


if __name__ == "__main__":
    main()
