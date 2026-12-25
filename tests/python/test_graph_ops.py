import math

import pytest

from libgsp import graph as gg

KINDS = [gg.SparseGraph, gg.DenseGraph]


def sample(kind):
    g = kind(5, directed=False)
    g.set_edges([(0, 1, 4.0), (0, 2, 1.0), (2, 1, 2.0), (1, 3, 5.0)], directed=False)
    return g


@pytest.mark.parametrize("kind", KINDS)
def test_paths(kind):
    g = sample(kind)
    d = g.dijkstra(0)
    assert d.distance[3] == 8.0 and d.path(3) == [0, 2, 1, 3]
    assert math.isinf(d.distance[4]) and d.path(4) == []
    assert g.bfs(0).distance[3] == 2.0
    a = gg.astar(g, 0, 3, lambda v: 0.0)
    assert a.cost == 8.0 and a.vertices == [0, 2, 1, 3]


@pytest.mark.parametrize("kind", KINDS)
def test_transform_filter_subgraph(kind):
    g = sample(kind)
    g.transform_weights_inplace(lambda w: 2 * w)
    assert g.dijkstra(0).distance[3] == 16.0
    g.filter_edges_inplace(lambda e: e.weight != 8.0)
    assert len(g.edges()) == 3
    sub = g.induced_subgraph([3, 1, 2])
    assert type(sub) is kind and sub.num_nodes == 3 and sub.dijkstra(0).distance[2] == 14.0
    with pytest.raises(ValueError):
        g.induced_subgraph([1, 1])


@pytest.mark.parametrize("kind", KINDS)
def test_convex_hull(kind):
    g = kind(5, directed=False)
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.1, 0.1, 0.1)]
    g.set_coords([gg.Coord(*p) for p in points])
    hull = g.convex_hull()
    assert hull.dimension == 3 and hull.vertices == [0, 1, 2, 3] and len(hull.faces) == 4
    flat = gg.convex_hull(g, nodes=[0, 1, 2])
    assert flat.dimension == 2 and flat.vertices == [0, 1, 2]
