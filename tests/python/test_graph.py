#!/bin/python3
"""The graphs from Python, with the standard library only: no test here imports numpy or scipy, and one checks (in a fresh
interpreter) that the binding does not import them either, and that `.numpy()` says what to do when numpy is not installed.
(test_graph_numpy.py: the same arrays with numpy and DLPack)."""
from __future__ import annotations

import array
import os
import subprocess
import sys
import textwrap

import pytest

from libgsp import graph

PATH = [(0, 1, 1.5), (1, 2, 2.5)]  # 0 --1.5-- 1 --2.5-- 2
DEGREES = [1.5, 4.0, 2.5]
LAPLACIAN = [[1.5, -1.5, 0.0], [-1.5, 4.0, -2.5], [0.0, -2.5, 2.5]]
KINDS = [graph.SparseGraph, graph.DenseGraph]


def path(kind):
    g = kind(3)
    g.set_edges(PATH, directed=False)
    return g


def as_rows(matrix, n=3):
    """A matrix of a graph as nested lists: a dense one is an Array, a sparse one is a SparseArray."""
    if hasattr(matrix, "tocoo"):
        coo = matrix.tocoo()
        rows, cols, values = (m.tolist() for m in (coo.rows, coo.cols, coo.data))
        out = [[0.0] * n for _ in range(n)]
        for i, j, v in zip(rows, cols, values):
            out[i][j] = v
        return out
    return matrix.tolist()


def square(values, n):
    """A float64 buffer seen as a n x n matrix (what a numpy array would be, with no numpy)."""
    return memoryview(array.array("d", values)).cast("B").cast("d", (n, n))


@pytest.mark.parametrize("kind", KINDS)
def test_both_kinds_are_a_graph(kind):
    g = path(kind)
    assert isinstance(g, graph.Graph)
    assert isinstance(g, graph.VertexGraph)
    assert g.num_nodes == 3
    assert not g.is_directed()
    assert repr(g).endswith("(num_nodes=3, directed=False)")


@pytest.mark.parametrize("kind", KINDS)
def test_degrees_and_laplacian_are_copies_in_the_form_of_the_kind(kind):
    g = path(kind)
    degrees = g.degrees()
    assert type(degrees).__name__ == "Array"
    assert (degrees.format, list(degrees.shape), degrees.dtype, degrees.tolist()) == ("d", [3], "float64", DEGREES)
    assert as_rows(g.laplacian()) == LAPLACIAN
    assert as_rows(g.weights()) == [[0.0, 1.5, 0.0], [1.5, 0.0, 2.5], [0.0, 2.5, 0.0]]
    if kind is graph.DenseGraph:
        laplacian = g.laplacian()
        assert type(laplacian).__name__ == "Array"
        assert list(laplacian.shape) == [3, 3]
        # stored by columns, as Eigen has it, and said so by the strides (bytes): not copied into rows, not transposed
        assert list(laplacian.strides) == [8, 24]
    else:
        m = g.laplacian()
        assert [a.dtype for a in (m.data, m.indices, m.indptr)] == ["float64", "int32", "int32"]
        rows = m.tocoo().rows.tolist()
        assert sorted(zip(rows, m.tocoo().cols.tolist())) == sorted(set(zip(rows, m.tocoo().cols.tolist())))  # one entry per cell


@pytest.mark.parametrize("kind", KINDS)
def test_what_was_given_does_not_change_when_the_graph_does(kind):
    g = path(kind)
    before = g.degrees()
    g.set_edges([(0, 1, 9.0)], directed=False)
    assert before.tolist() == DEGREES
    assert g.degrees().tolist() == [9.0, 9.0, 0.0]


@pytest.mark.parametrize("kind", KINDS)
def test_a_function_is_a_method_and_a_function_of_the_module(kind):
    g = path(kind)
    assert graph.degrees(g).tolist() == g.degrees().tolist() == DEGREES
    assert as_rows(graph.laplacian(g)) == as_rows(g.laplacian())
    assert type(graph.clone(g)) is kind


@pytest.mark.parametrize("kind", KINDS)
def test_weights_from_any_float64_buffer_or_from_lists(kind):
    n = 3
    values = [0.0, 1.5, 0.0, 1.5, 0.0, 2.5, 0.0, 2.5, 0.0]
    a, b = kind(n), kind(n)
    a.set_weights(square(values, n), directed=False)
    b.set_weights([values[i * n:(i + 1) * n] for i in range(n)], directed=False)
    for g in (a, b):
        assert as_rows(g.laplacian()) == LAPLACIAN
    # a buffer of another type is refused, not converted behind the user's back
    ints = memoryview(array.array("i", range(9))).cast("B").cast("i", (3, 3))
    with pytest.raises(TypeError):
        a.set_weights(ints)
    with pytest.raises(ValueError, match="square"):
        a.set_weights([[0.0, 1.0], [1.0]])


@pytest.mark.parametrize("kind", KINDS)
def test_a_directed_graph_keeps_the_direction_and_the_order_of_rows_and_columns(kind):
    expected = [[0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]]
    g = kind(3, directed=True)
    g.set_edges([(0, 1, 2.0), (1, 2, 3.0)], directed=True)
    assert g.is_directed()
    assert as_rows(g.weights()) == expected
    h = kind(3)
    h.set_weights(square([0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0], 3), directed=True)  # a buffer, row by row
    assert as_rows(h.weights()) == expected
    assert h.degrees().tolist() == [2.0, 3.0, 0.0]  # out-degrees: the sum of each row


@pytest.mark.parametrize("kind", KINDS)
def test_operations_that_make_a_new_graph_give_the_same_kind(kind):
    g = path(kind)
    h = g.clone()
    assert type(h) is kind
    assert h is not g
    doubled = g.add(h)
    assert type(doubled) is kind
    assert as_rows(doubled.weights()) == [[0.0, 3.0, 0.0], [3.0, 0.0, 5.0], [0.0, 5.0, 0.0]]
    assert as_rows((g + h).weights()) == as_rows(doubled.weights())
    assert g.degrees().tolist() == DEGREES  # the operands are as they were
    assert type(g.mul(h)) is kind
    assert type(g.kron(h)) is kind
    assert type(g * h) is kind
    assert g.kron(h).num_nodes == 9


@pytest.mark.parametrize("kind", KINDS)
def test_inplace_changes_the_graph_and_gives_it_back(kind):
    g, h = path(kind), path(kind)
    assert g.degrees().tolist() == DEGREES  # the cache is filled: the change must not leave it stale
    assert g.add_inplace(h) is g
    assert g.degrees().tolist() == [3.0, 8.0, 5.0]
    assert graph.add_inplace(g, h) is g
    assert g.degrees().tolist() == [4.5, 12.0, 7.5]
    g += h
    assert g.degrees().tolist() == [6.0, 16.0, 10.0]


def test_the_kinds_are_converted_between_each_other():
    sparse, dense = path(graph.SparseGraph), path(graph.DenseGraph)
    assert type(sparse.to_dense()) is graph.DenseGraph
    assert type(dense.to_sparse()) is graph.SparseGraph
    assert type(graph.to_dense(sparse)) is graph.DenseGraph
    assert as_rows(sparse.to_dense().laplacian()) == LAPLACIAN
    assert as_rows(dense.to_sparse().laplacian()) == LAPLACIAN


def test_two_kinds_are_not_mixed_silently():
    sparse, dense = path(graph.SparseGraph), path(graph.DenseGraph)
    with pytest.raises(TypeError):
        sparse.add(dense)
    with pytest.raises(TypeError):
        graph.add(dense, sparse)
    with pytest.raises(TypeError):
        sparse + dense
    with pytest.raises(TypeError):
        graph.laplacian([[0.0]])


def test_edges_and_vertices():
    g = path(graph.DenseGraph)
    g.set_names(["a", "b", "c"])
    g.set_coord(1, 1.0, 2.0)
    assert g.names == ["a", "b", "c"]
    assert g.name(2) == "c"
    assert g.coord(1).y == 2.0
    edges = [(e.source, e.target, e.weight) for e in g.edges()]
    assert set(PATH) <= set(edges)  # (an undirected graph may list each edge in both directions)
    assert [e.weight for e in g.iter_edges()] != []


def _run(script, **extra_env):
    env = {**os.environ, **extra_env}
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], capture_output=True, text=True, env=env, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_nothing_imports_numpy_or_scipy_even_when_they_are_installed():
    out = _run("""
        import sys
        from libgsp import graph
        for kind in (graph.SparseGraph, graph.DenseGraph):
            g = kind(3)
            g.set_edges([(0, 1, 1.5), (1, 2, 2.5)], directed=False)
            g.laplacian(); g.degrees(); g.weights(); g.normalized_laplacian(); g.to_dense().kron(g.to_dense())
            memoryview(g.degrees()); g.degrees().__dlpack__(); g.degrees().tolist()
        print([m for m in ("numpy", "scipy", "torch") if m in sys.modules])
    """)
    assert out == "[]"


def test_the_numpy_method_without_numpy_says_what_to_do():
    out = _run("""
        import sys
        sys.modules["numpy"] = None  # numpy "is not installed": `import numpy` fails
        from libgsp import graph
        g = graph.DenseGraph(3)
        g.set_edges([(0, 1, 1.5)], directed=False)
        try:
            g.degrees().numpy()
        except ImportError as exc:
            print("NumPy is not installed" in str(exc), "memoryview(x)" in str(exc))
    """)
    assert out == "True True"


@pytest.mark.parametrize("kind", KINDS)
def test_an_array_lives_as_long_as_anything_that_uses_it(kind):
    g = path(kind)
    degrees = g.degrees()
    view = memoryview(degrees)
    capsule = degrees.__dlpack__()
    del g, degrees  # the graph and the Array go: the buffer and the capsule keep the memory
    assert view.tolist() == DEGREES
    assert type(capsule).__name__ == "PyCapsule"
    del view, capsule


@pytest.mark.parametrize("kind", KINDS)
def test_dlpack_says_it_is_on_the_cpu_and_gives_a_capsule_per_call(kind):
    degrees = path(kind).degrees()
    assert tuple(degrees.__dlpack_device__()) == (1, 0)
    assert type(degrees.__dlpack__()).__name__ == type(degrees.__dlpack__()).__name__ == "PyCapsule"


@pytest.mark.parametrize("kind", KINDS)
def test_an_empty_graph_gives_empty_arrays(kind):
    g = kind(0)
    assert list(g.degrees().shape) == [0]
    if kind is graph.DenseGraph:
        assert list(g.laplacian().shape) == [0, 0]
    else:
        m = g.laplacian()
        assert [a.size for a in (m.data, m.indices, m.indptr)] == [0, 0, 1]
