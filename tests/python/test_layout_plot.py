"""Layouts, PageRank and graph plots from Python, with the standard library only."""
from __future__ import annotations

import pytest

from libgsp import graph, layout, plot, spectral

KINDS = [graph.SparseGraph, graph.DenseGraph]
LAYOUTS = ["Spring", "Stress", "SparseStress", "ForceAtlas2", "Radial", "Shell", "Circular", "Random", "Auto"]


def ring(kind, n=12):
    g = kind(n)
    g.set_edges([(i, (i + 1) % n, 1.0 + 0.1 * (i % 3)) for i in range(n)], directed=False)
    return g


@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize("kind", KINDS)
def test_every_layout_gives_n_by_3_coordinates(name, kind):
    xyz = getattr(layout, name)().set_dim(2).compute(ring(kind))
    assert xyz.shape == (12, 3)
    assert all(row[2] == 0.0 for row in xyz.tolist())


def test_setters_chain_and_edges_without_a_graph():
    spring = layout.Spring().set_seed(3).set_iterations(10).set_theta(0.0)
    assert type(spring) is layout.Spring
    assert spring.compute(4, [(0, 1), (1, 2, 2.0), (2, 3)]).shape == (4, 3)
    with pytest.raises(ValueError):
        layout.Spring().set_dim(1)
    with pytest.raises(TypeError):
        layout.Circular().compute(3, [(0,)])


@pytest.mark.parametrize("kind", KINDS)
def test_pagerank_sums_to_one(kind):
    rank = spectral.pagerank(ring(kind)).tolist()
    assert len(rank) == 12
    assert sum(rank) == pytest.approx(1.0)


def test_plot_channels_and_html(tmp_path):
    g = ring(graph.SparseGraph)
    gp = plot.GraphPlot(g)
    assert gp.set_node_size(spectral.pagerank(g), range=(3, 14)) is gp
    gp.set_node_color(lambda i: i % 3).set_edge_width(lambda u, v, w: w).set_edge_width_by_weight()
    gp.set_node_labels([str(i) for i in range(12)])
    gp.set_node_size([1] * 12, scale="linear")
    fig = plot.Figure("ring")
    fig.subplot(0).set_view("webgl").plot(gp)
    path = tmp_path / "ring.html"
    fig.save_html(str(path))
    assert "barMin" in path.read_text(encoding="utf-8")


def test_bad_values_are_errors():
    gp = plot.GraphPlot(ring(graph.SparseGraph))
    with pytest.raises(ValueError):
        gp.set_node_size([1.0])
    with pytest.raises(ValueError):
        gp.set_node_size([1.0] * 12, scale="cubic")
    with pytest.raises(TypeError):
        gp.set_node_size("big")
    with pytest.raises(ValueError):
        plot.Figure().subplot(0).set_view("hybrid")
