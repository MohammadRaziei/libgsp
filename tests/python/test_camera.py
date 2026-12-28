from __future__ import annotations

import pytest
from libgsp.graph import DenseGraph

from libgsp.plot import Figure, SignalStyle, colormap


def test_camera_zoom_and_save_svg(tmp_path):
    graph = DenseGraph(3)
    graph.set_edges([(0, 1, 1.0), (1, 2, 1.0)], directed=False)
    fig = Figure("camera")
    axis = fig.subplot(0)
    axis.graph(graph)
    path = tmp_path / "graph.svg"
    axis.set_camera(30, 25).save_svg(str(path))
    plain = path.read_text()
    axis.set_zoom(2.0).save_svg(str(path))
    assert path.read_text() != plain
    with pytest.raises(ValueError, match="setZoom"):
        axis.set_zoom(0)


def test_signal_colormap(tmp_path):
    graph = DenseGraph(3)
    graph.set_edges([(0, 1, 1.0), (1, 2, 1.0)], directed=False)
    fig = Figure("color")
    axis = fig.subplot(0)
    plot = axis.graph(graph)
    plot.set_signal([-1.0, 0.0, 1.0]).set_signal_style(SignalStyle.COLOR)
    path = tmp_path / "graph.svg"
    axis.save_svg(str(path))
    default = path.read_text()
    plot.set_colormap(colormap.Jet().set_levels(4)).set_color_range(-2, 2)
    axis.save_svg(str(path))
    assert path.read_text() != default
    plot.set_colormap(colormap.Custom([(0, 0, 0), (255, 255, 255)]))
    with pytest.raises(ValueError, match="setLevels"):
        colormap.Gray().set_levels(1)
    with pytest.raises(TypeError):
        plot.set_colormap("jet")
