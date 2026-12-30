#!/bin/python3
"""The arrays of the graphs with numpy, when it is installed (the binding needs none: test_graph.py): numpy.asarray, `.numpy()` and
numpy.from_dlpack see the memory of the Array, with no copy."""
from __future__ import annotations

import pytest

from libgsp import graph, spectral

np = pytest.importorskip("numpy")

KINDS = [graph.SparseGraph, graph.DenseGraph]
LAPLACIAN = [[1.5, -1.5, 0.0], [-1.5, 4.0, -2.5], [0.0, -2.5, 2.5]]


def path(kind):
    g = kind(3)
    g.set_edges([(0, 1, 1.5), (1, 2, 2.5)], directed=False)
    return g


@pytest.mark.parametrize("kind", KINDS)
def test_asarray_the_numpy_method_and_dlpack_are_one_memory(kind):
    degrees = path(kind).degrees()
    a, b, c = np.asarray(degrees), degrees.numpy(), np.from_dlpack(degrees)
    assert a.tolist() == b.tolist() == c.tolist() == [1.5, 4.0, 2.5]
    a[0] = 42.0  # one write, seen by the Array and by the others
    assert degrees.tolist()[0] == b[0] == c[0] == 42.0


def test_a_dense_matrix_is_neither_copied_nor_transposed():
    laplacian = path(graph.DenseGraph).laplacian()
    m = laplacian.numpy()
    assert m.tolist() == LAPLACIAN
    assert m.flags.f_contiguous  # by columns, as Eigen has it
    assert np.from_dlpack(laplacian).tolist() == LAPLACIAN


def test_a_sparse_matrix_has_coo_arrays_that_numpy_can_scatter():
    coo = path(graph.SparseGraph).laplacian().tocoo()
    rows, cols, values = (a.numpy() for a in (coo.rows, coo.cols, coo.data))
    assert [a.dtype.name for a in (rows, cols, values)] == ["int64", "int64", "float64"]
    m = np.zeros((3, 3))
    m[rows, cols] = values
    assert m.tolist() == LAPLACIAN


@pytest.mark.parametrize("kind", KINDS)
def test_numpy_arrays_go_in_as_weights_with_their_strides_and_without_conversion(kind):
    expected = [[0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]]
    w = np.array(expected)
    for source in (w, np.asfortranarray(w), w.T.copy().T):  # C order, Fortran order, a transposed view
        g = kind(3)
        g.set_weights(source, directed=True)
        assert g.to_dense().weights().numpy().tolist() == expected
    g = kind(3)
    with pytest.raises(TypeError):
        g.set_weights(w.astype(np.float32))
    with pytest.raises(TypeError):
        g.set_weights(w.astype(np.int64))


def test_an_array_goes_back_in_as_an_argument():
    g = graph.DenseGraph(3)
    g.set_weights(path(graph.DenseGraph).weights(), directed=False)
    assert g.laplacian().tolist() == LAPLACIAN


# ---- signals ----------------------------------------------------------------------------------------------------------------


def test_a_numpy_array_is_a_signal_of_the_same_type_and_only_of_that_type():
    values = np.array([1.0, 2.0, 3.0])
    assert graph.SignalDouble(values).to_list() == [1.0, 2.0, 3.0]
    assert graph.SignalFloat(values.astype(np.float32)).to_list() == [1.0, 2.0, 3.0]
    assert graph.SignalDouble(np.asfortranarray(values)[::1]).size() == 3
    for wrong in (values.astype(np.float32), values.astype(np.int64)):
        with pytest.raises(TypeError):
            graph.SignalDouble(wrong)
    with pytest.raises(TypeError):
        graph.SignalFloat(values)
    assert graph.SignalDouble(values[::2]).to_list() == [1.0, 3.0]  # strides are read, not assumed


def test_the_values_of_a_signal_turn_into_numpy_with_numpy_asarray_dlpack_or_the_method():
    values = graph.Signal([1.0, None, 3.0]).values()
    assert np.asarray(values).tolist() == values.numpy().tolist() == np.from_dlpack(values).tolist() == [1.0, 0.0, 3.0]
    assert values.numpy().dtype == np.float64
    assert graph.SignalFloat([1.0]).values().numpy().dtype == np.float32


def test_a_numpy_matrix_times_a_signal_with_any_order_of_memory():
    s = graph.Signal([1.0, 2.0, 3.0])
    expected = [-1.5, -1.0, 2.5]
    laplacian = np.array(LAPLACIAN)
    for matrix in (laplacian, np.asfortranarray(laplacian), laplacian.T.copy().T):
        assert s.mul(matrix).to_list() == expected
    assert s.mul(path(graph.DenseGraph).laplacian().numpy()).to_list() == expected  # what a graph gives, as numpy
    with pytest.raises(TypeError):
        s.mul(laplacian.astype(np.float32))


# ---- spectral ---------------------------------------------------------------------------------------------------------------------


def ring(kind, n=14):
    g = kind(n)
    edges = [(i, (i + 1) % n, 1.0 + 0.1 * (i % 3)) for i in range(n)]
    edges += [(i, i + 5, 0.5) for i in range(0, n - 5, 7)]
    g.set_edges(edges, directed=False)
    return g


@pytest.mark.parametrize("kind", KINDS)
def test_the_exact_engine_agrees_with_numpy_linalg_eigh(kind):
    g = ring(kind)
    laplacian = np.asarray(ring(graph.DenseGraph).laplacian())
    f = spectral.DenseGraphFourier(g)
    assert np.allclose(f.theta().numpy(), np.linalg.eigvalsh(laplacian), atol=1e-10)
    basis = f.basis.numpy()  # no copy of the Array's memory: a view
    assert np.allclose(basis.T @ basis, np.eye(14), atol=1e-12)
    assert np.allclose(basis @ np.diag(f.theta().numpy()) @ basis.T, laplacian, atol=1e-11)
    assert np.from_dlpack(f.basis).shape == (14, 14)


def test_numpy_arrays_go_into_a_transform_with_any_order_of_memory_and_only_float64():
    f = spectral.DenseGraphFourier(ring(graph.DenseGraph))
    x = np.sin(np.arange(14) * 0.7)
    expected = np.linalg.eigh(np.asarray(ring(graph.DenseGraph).laplacian()))[1].T @ x
    assert np.allclose(np.abs(f.forward(x).numpy()), np.abs(expected), atol=1e-10)  # up to the sign of each eigenvector
    assert np.allclose(f.forward(np.stack([x, x], axis=1)).numpy()[:, 1], f.forward(x).numpy())  # columns
    assert np.allclose(f.forward(np.asfortranarray(np.stack([x, 2 * x], axis=1))).numpy()[:, 1], 2 * f.forward(x).numpy())
    assert np.allclose(f.forward(np.repeat(x, 2)[::2]).numpy(), f.forward(x).numpy())  # a strided view
    assert np.allclose(f.backward(f.forward(x)).numpy(), x, atol=1e-12)
    for wrong in (x.astype(np.float32), np.arange(14)):
        with pytest.raises(TypeError):
            f.forward(wrong)


def test_a_numpy_result_shares_the_memory_of_the_array_it_came_from():
    f = spectral.DenseGraphFourier(ring(graph.DenseGraph))
    spectrum = f.forward(np.ones(14))
    view = spectrum.numpy()
    view[0] = 123.0
    assert spectrum.tolist()[0] == 123.0
    assert np.from_dlpack(spectrum)[0] == 123.0
