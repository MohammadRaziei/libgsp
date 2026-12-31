"""Every graph generator from Python, with the standard library only."""
from __future__ import annotations

import pytest

from libgsp import generators as gg
from libgsp import graph, layout, plot, spectral

CASES = {
    "Complete": (6,), "Path": (6,), "Ring": (8,), "Star": (6,), "Grid2d": (3, 4), "Torus": (3, 4), "BalancedTree": (2, 3),
    "Wheel": (7,), "CompleteBipartite": (3, 4), "FullyConnected": ([3, 4, 2],), "Grid3d": (2, 3, 4), "Hypercube": (3,), "RingOfCliques": (3, 4),
    "Circulant": (8, [1, 2]), "Harary": (8, 3), "Rook": (3, 4), "GeneralizedPetersen": (5, 2), "Petersen": (),
    "ErdosRenyi": (30, 0.2), "BarabasiAlbert": (30, 2), "RandomRegular": (20, 4), "StochasticBlockModel": (30, 3, 0.5, 0.05),
    "WattsStrogatz": (20, 4, 0.1), "NewmanWattsStrogatz": (20, 4, 0.1), "RandomTree": (20,),
    "NearestNeighbors": ([[float(i), float(i * i % 7)] for i in range(20)],), "Sensor": (30,), "SwissRoll": (30,),
    "TwoMoons": (30,), "Sphere": (30,), "RandomGeometric": (30, 0.4),
    "Comet": (8, 3), "Iran": (60,), "Spiral": (30,),
}


def test_every_generator_is_listed():
    assert set(gg.__all__) == set(CASES) | {"GraphGenerator", "EdgeGraph"}


@pytest.mark.parametrize("name", CASES)
def test_generator_builds_both_kinds(name):
    generator = getattr(gg, name)(*CASES[name])
    assert type(generator.build()) is graph.SparseGraph
    assert type(generator.build_dense()) is graph.DenseGraph


def test_setters_chain_in_any_order():
    g = gg.ErdosRenyi(30, 0.2)
    assert g.set_layout(layout.Circular()).set_seed(3) is g
    assert g.clear_layout().set_layout(layout.Auto().set_dim(2)) is g
    sensor = gg.Sensor(30).set_neighbors(4).set_sigma(0.5).set_weighted(True).set_mutual(False).set_seed(1)
    assert sensor.build() is not None
    assert gg.TwoMoons(30).set_noise(0.1).build() is not None
    assert gg.RandomGeometric(30, 0.5).set_dimension(3).build() is not None
    assert sum(spectral.pagerank(g.build()).tolist()) == pytest.approx(1.0)
    assert sum(g.build().pagerank(0.5).tolist()) == pytest.approx(1.0)


def test_bad_arguments_are_errors():
    with pytest.raises(ValueError):
        gg.ErdosRenyi(10, 2.0)


def test_edge_graph_has_the_edges_and_works_with_layouts_and_plots():
    generator = gg.BarabasiAlbert(40, 2).set_seed(1)
    edges = generator.build_edge_graph()
    assert type(edges) is gg.EdgeGraph
    assert type(edges.to_sparse()) is graph.SparseGraph
    assert type(edges.to_dense()) is graph.DenseGraph
    assert layout.Circular().compute(edges).shape == (40, 3)
    plot.Figure().subplot(0).graph(edges)
