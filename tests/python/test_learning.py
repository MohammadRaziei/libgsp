"""learn_graph: needs no numpy (lists go in); numpy arrays give the same graph."""
from __future__ import annotations

import random

import pytest

from libgsp import generators, graph, learning, spectral

rng = random.Random(1)
POINTS = [[rng.random(), rng.random()] for _ in range(60)]


def triple(g):
    """The weight matrix as (rows, cols, values) lists."""
    coo = g.to_sparse().weights().tocoo()
    return [array.tolist() for array in (coo.rows, coo.cols, coo.data)]


@pytest.mark.parametrize("knn", [0, 10])
def test_learns_an_edge_graph_over_the_points(knn):
    g = learning.learn_graph(POINTS, k=4, knn=knn)
    assert isinstance(g, graph.EdgeGraph)
    assert g.num_nodes == len(POINTS)
    assert len(triple(g)[0]) > len(POINTS)


def test_numpy_and_lists_give_the_same_graph():
    np = pytest.importorskip("numpy")
    a = learning.learn_graph(np.asfortranarray(POINTS), k=4)  # by columns: the strides are honoured
    assert triple(a) == triple(learning.learn_graph(POINTS, k=4))


@pytest.mark.parametrize("points, kwargs", [([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], {"k": 1}), (POINTS, {"k": 0})])
def test_bad_input_raises(points, kwargs):
    with pytest.raises(ValueError):
        learning.learn_graph(points, **kwargs)


@pytest.mark.parametrize("knn", [0, 10])
def test_l2_degrees(knn):
    g = learning.learn_graph(POINTS, knn=knn, l2_a=1.0)
    rows, _, weights = triple(g)
    assert len(rows) > 0
    assert sum(weights) == pytest.approx(len(POINTS), rel=0.02)  # 2 sum(w) = n, both directions listed


def test_tcer_does_not_depend_on_the_basis():
    g = generators.Ring(64).build()  # a ring: eigenvalues come in pairs
    x = [[rng.random(), rng.random()] for _ in range(64)]
    dense, sparse = spectral.DenseGraphFourier(g), spectral.SparseGraphFourier(g)
    assert learning.tcer(sparse, x) == pytest.approx(learning.tcer(dense, x), abs=1e-8)
    assert learning.stationarity_ratio(sparse, x) == pytest.approx(learning.stationarity_ratio(dense, x), abs=1e-8)


def test_tcer_of_a_learned_graph():
    g = learning.learn_graph(POINTS, k=4)
    f = spectral.DenseGraphFourier(g.to_sparse())
    assert 0.0 <= learning.tcer(f, POINTS) < 1.0  # the two coordinates as signals

