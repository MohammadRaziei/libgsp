import pytest

from libgsp import geometry, graph as gg


def test_points_as_tuples_and_coords():
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for data in (points, [gg.Coord(*p) for p in points]):
        hull = geometry.convex_hull(data)
        assert hull.dimension == 3 and hull.vertices == [0, 1, 2, 3]
        assert hull.volume == pytest.approx(1 / 6)
        assert geometry.bounding_box(data).size == [1, 1, 1]


def test_delaunay_builds_a_graph():
    mesh = geometry.delaunay([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 1, 0)])
    assert len(mesh.triangles) == 4 and len(mesh.edges) == 8


@pytest.mark.parametrize("kind", (gg.SparseGraph, gg.DenseGraph))
def test_graph_coords(kind):
    g = kind(3)
    g.set_coords([gg.Coord(0, 0), gg.Coord(1, 0), gg.Coord(0, 1)])
    assert g.coords.tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert geometry.convex_hull(g.coords).area == pytest.approx(0.5)


def test_bad_points():
    with pytest.raises(TypeError):
        geometry.convex_hull("abc")
    with pytest.raises(TypeError):
        geometry.convex_hull([(0, 0)])
