from __future__ import annotations

import pytest
from libgsp.graph import DenseGraph

from libgsp.plot import Figure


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
