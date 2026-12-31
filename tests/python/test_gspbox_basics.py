import pytest

from libgsp import filters, generators, spectral


def test_graphs():
    assert len(generators.Comet(8, 3).build().edges()) == 7
    assert len(generators.Complete(4).build().line_graph().edges()) == 12
    assert len(generators.Spiral(60).set_turns(2).set_bandwidth(2).set_seed(1).build().edges()) <= 59


def test_operators():
    np = pytest.importorskip("numpy")
    g = generators.Path(6).build()
    f = filters.GraphFilter(g.laplacian(), filters.Simoncelli())
    atoms = filters.localize(f, [2, 4])
    assert [np.asarray(a).shape for a in atoms] == [(6, 2), (6, 2)]
    transform = spectral.DenseGraphFourier(g)
    assert np.linalg.norm(spectral.modulate(transform, np.ones((6, 1)), 3)) == pytest.approx(np.sqrt(6))
    assert np.asarray(spectral.laplacian_eigenmaps(g, 2)).shape == (6, 2)
    for design in (filters.HalfCosine(4), filters.Expwin(), filters.Papadakis()):
        filters.GraphFilter(g.laplacian(), design)
