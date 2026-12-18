#!/bin/python3
"""The arrays of the graphs with numpy, when it is installed (the binding needs none: test_graph.py): numpy.asarray, `.numpy()` and
numpy.from_dlpack see the memory of the Array, with no copy."""
from __future__ import annotations

import pytest

from libgsp import graph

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


def test_a_sparse_matrix_is_three_arrays_that_numpy_can_scatter():
    rows, cols, values = (a.numpy() for a in path(graph.SparseGraph).laplacian())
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
