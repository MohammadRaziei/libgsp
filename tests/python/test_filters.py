import math

import pytest

from libgsp import filters, graph


def path(directed=False):
    g = graph.SparseGraph(3)
    g.set_edges([(0, 1, 1.0), (1, 2, 1.0)], directed=directed)
    return g


# the laplacian of the path has eigenvalues 0, 1 and 3; [1, 0, -1] is the eigenvector of 1
X = [1.0, 0.0, -1.0]


def values(y):
    return pytest.approx(y, abs=1e-8)


def test_heat_on_an_eigenvector():
    f = filters.GraphFilter(path().laplacian(), filters.Heat(0.5))
    a = math.exp(-0.5)
    assert f(X).tolist() == values([a, 0.0, -a])
    assert f(graph.SignalDouble(X)).to_list() == values([a, 0.0, -a])


def test_python_kernel_and_dense_matrix():
    f = filters.GraphFilter(path().to_dense().laplacian(), lambda lam: 2.0 * lam)
    assert f(X).tolist() == values([2.0, 0.0, -2.0])


def test_bank_analysis_and_inverse():
    f = filters.GraphFilter(path().laplacian(), filters.Meyer(3), order=60)
    assert f.num_kernels == 3
    bands = f.analysis(X)
    assert len(bands) == 3
    assert f.inverse(bands).tolist() == pytest.approx(X, abs=1e-6)
    with pytest.raises(ValueError):
        f(X)


def test_matrix_signals_keep_their_shape():
    np = pytest.importorskip("numpy")
    f = filters.GraphFilter(path().laplacian(), filters.Tikhonov(1.0))
    y = f(np.column_stack([X, X])).numpy()
    assert y.shape == (3, 2) and y[0].tolist() == values([0.5, 0.5])


def test_errors():
    with pytest.raises(ValueError):
        filters.GraphFilter(path(directed=True).laplacian(), filters.Heat(1.0))
    with pytest.raises(TypeError):
        filters.GraphFilter(path().laplacian(), 3)
    with pytest.raises(ZeroDivisionError):
        filters.GraphFilter(path().laplacian(), lambda lam: 1 / 0)
