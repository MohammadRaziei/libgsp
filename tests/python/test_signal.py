#!/bin/python3
"""The signals from Python, with the standard library only (test_graph_numpy.py: the same with numpy and DLPack)."""
from __future__ import annotations

import array
import gc
import os
import subprocess
import sys
import textwrap

import pytest

from libgsp import graph

TYPES = [graph.SignalDouble, graph.SignalFloat]
CODES = {graph.SignalDouble: "d", graph.SignalFloat: "f"}


def buffer(kind, values):
    return memoryview(array.array(CODES[kind], values))


def path(kind=graph.DenseGraph):
    g = kind(3)
    g.set_edges([(0, 1, 1.5), (1, 2, 2.5)], directed=False)
    return g


def test_signal_is_the_double_one():
    assert graph.Signal is graph.SignalDouble


@pytest.mark.parametrize("kind", TYPES)
def test_a_signal_from_a_size_a_list_or_a_buffer(kind):
    assert len(kind()) == 0
    assert kind(3).to_list() == [0.0, 0.0, 0.0]
    assert kind([1, 2.5, None]).to_list() == [1.0, 2.5, None]  # None: a missing value
    assert kind((1.0, 2.0)).to_list() == [1.0, 2.0]
    s = kind(buffer(kind, [1.0, 2.0, 3.0]), mask=graph.SignalMask([True, False, True]))
    assert s.to_list() == [1.0, None, 3.0]
    assert s.mask.tolist() == [True, False, True]


@pytest.mark.parametrize("kind", TYPES)
def test_nothing_is_converted_behind_the_users_back(kind):
    other = graph.SignalFloat if kind is graph.SignalDouble else graph.SignalDouble
    with pytest.raises(TypeError):
        kind(buffer(other, [1.0, 2.0]))  # float32 into a double signal, and the other way
    with pytest.raises(TypeError):
        kind(range(3))  # a sequence that is not a list or a tuple
    with pytest.raises(TypeError):
        kind(["1", "2"])
    with pytest.raises(ValueError, match="not negative"):
        kind(-1)
    with pytest.raises(ValueError, match="size mismatch"):
        kind(buffer(kind, [1.0, 2.0, 3.0]), mask=graph.SignalMask(2))  # the sizes differ


@pytest.mark.parametrize("kind", TYPES)
def test_elements_by_index_the_way_python_does_it(kind):
    s = kind([1.0, None, 3.0])
    assert (s[0], s[1], s[-1]) == (1.0, None, 3.0)
    assert list(s) == [1.0, None, 3.0]  # iteration stops with the IndexError of the last index
    s[1] = 2.0
    s[-1] = None
    assert s.to_list() == [1.0, 2.0, None]
    assert s.set(0, 9.0) is s
    assert s.get(0) == 9.0
    for bad in (3, -4, 2**40):
        with pytest.raises(IndexError):
            s[bad]
        with pytest.raises(IndexError):
            s[bad] = 1.0


@pytest.mark.parametrize("kind", TYPES)
def test_values_are_an_array_copy_and_masked_values_are_zero(kind):
    s = kind([1.0, None, 3.0])
    v = s.values()
    assert type(v).__name__ == "Array"
    assert (v.dtype, v.format, list(v.shape), v.tolist()) == (("float64" if kind is graph.SignalDouble else "float32"), CODES[kind], [3], [1.0, 0.0, 3.0])
    s[0] = 7.0
    assert v.tolist() == [1.0, 0.0, 3.0]  # a copy: the signal changed later
    assert graph.values(s).tolist() == s.values().tolist() == [7.0, 0.0, 3.0]
    assert graph.to_list(s) == s.to_list()


@pytest.mark.parametrize("kind", TYPES)
def test_operators_and_functions_combine_values_and_masks(kind):
    a, b = kind([4.0, None, 6.0]), kind([2.0, 3.0, None])
    assert (a + b).to_list() == [6.0, None, None]
    assert (a - b).to_list() == [2.0, None, None]
    assert (a * b).to_list() == [8.0, None, None]
    assert (a / b).to_list() == [2.0, None, None]
    for name, op in (("add", 6.0), ("sub", 2.0), ("multiply", 8.0), ("divide", 2.0)):
        assert getattr(a, name)(b).to_list()[0] == op
        assert getattr(graph, name)(a, b).to_list()[0] == op
        assert type(getattr(a, name)(b)) is kind
    assert a.to_list() == [4.0, None, 6.0]  # the operands are as they were


@pytest.mark.parametrize("kind", TYPES)
def test_inplace_changes_the_signal_and_gives_it_back(kind):
    a, b = kind([4.0, 6.0]), kind([2.0, 3.0])
    assert a.add_inplace(b) is a
    assert a.to_list() == [6.0, 9.0]
    assert graph.sub_inplace(a, b) is a
    assert a.to_list() == [4.0, 6.0]
    a *= b
    assert a.to_list() == [8.0, 18.0]
    a /= b
    assert a.to_list() == [4.0, 6.0]
    a += b
    a -= b
    assert a.to_list() == [4.0, 6.0]
    assert a.multiply_inplace(b).divide_inplace(b) is a


def test_a_size_that_does_not_match_is_an_error_not_an_out_of_bounds_access():
    a, b = graph.SignalDouble([1.0, 2.0, 3.0]), graph.SignalDouble([1.0, 2.0])
    for op in (a.add, a.sub, a.multiply, a.divide, a.add_inplace, a.divide_inplace):
        with pytest.raises(ValueError, match="size mismatch"):
            op(b)
    with pytest.raises(ValueError, match="size mismatch"):
        a + b
    assert a.to_list() == [1.0, 2.0, 3.0]


def test_the_two_types_are_not_mixed_silently():
    d, f = graph.SignalDouble([1.0]), graph.SignalFloat([1.0])
    with pytest.raises(TypeError):
        d + f
    with pytest.raises(TypeError):
        d.add(f)
    with pytest.raises(TypeError):
        graph.add(f, d)
    with pytest.raises(TypeError):
        graph.values([1.0])


@pytest.mark.parametrize("kind", TYPES)
def test_compressed_keeps_the_values_that_are_there(kind):
    s = kind([1.0, None, 3.0])
    c = s.compressed()
    assert type(c) is kind
    assert c.to_list() == [1.0, 3.0]
    assert graph.compressed(s).to_list() == [1.0, 3.0]


def test_the_mask():
    m = graph.SignalMask([True, False, True])
    assert (len(m), m.size(), m.nnz()) == (3, 3, 2)
    assert (m[0], m[1], m[-1]) == (True, False, True)
    m[1] = True
    assert m.tolist() == [True, True, True]
    both = graph.SignalMask([True, False]) + graph.SignalMask([False, True])
    assert both.tolist() == [False, False]
    with pytest.raises(IndexError):
        m[3]
    with pytest.raises(TypeError):
        graph.SignalMask([1, 0])  # booleans, not numbers
    s = graph.SignalDouble([1.0, 2.0, 3.0])
    s.set_mask(graph.SignalMask([True, False, True]))
    assert s.to_list() == [1.0, None, 3.0]
    s.set_mask(1, True)
    assert s.to_list() == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="size mismatch"):
        s.set_mask(graph.SignalMask(5))


@pytest.mark.parametrize("graph_kind", [graph.DenseGraph, graph.SparseGraph])
def test_a_matrix_times_a_signal_takes_what_the_graphs_give(graph_kind):
    s = graph.SignalDouble([1.0, 2.0, 3.0])
    expected = [-1.5, -1.0, 2.5]  # the laplacian of the path times (1, 2, 3)
    laplacian = path(graph_kind).laplacian()  # an Array (stored by columns) or a COO triple
    assert s.mul(laplacian).to_list() == expected
    assert type(s.mul(laplacian)) is graph.SignalDouble
    assert s.to_list() == [1.0, 2.0, 3.0]
    assert s.mul_inplace(laplacian) is s
    assert s.to_list() == expected


@pytest.mark.parametrize("graph_kind", [graph.DenseGraph, graph.SparseGraph])
def test_a_float32_signal_does_not_take_the_float64_matrix_of_a_graph_without_a_word(graph_kind):
    with pytest.raises(TypeError):
        graph.SignalFloat([1.0, 2.0, 3.0]).mul(path(graph_kind).laplacian())


@pytest.mark.parametrize("kind", [graph.SignalDouble])
def test_a_matrix_as_lists_or_as_a_rectangular_coo(kind):
    s = kind([1.0, 2.0, 3.0])
    assert s.mul([[1, 0, 0], [0, 1, 1]]).to_list() == [1.0, 5.0]

    def idx(xs):
        return memoryview(array.array("q", xs))

    coo = (idx([0, 1, 1]), idx([0, 1, 2]), buffer(kind, [1.0, 1.0, 1.0]))
    assert s.mul(coo, shape=(2, 3)).to_list() == [1.0, 5.0]
    with pytest.raises(ValueError, match="out of the shape"):
        s.mul(coo, shape=(2, 2))
    with pytest.raises(ValueError, match="one length"):
        s.mul((idx([0]), idx([0, 1]), buffer(kind, [1.0])))


@pytest.mark.parametrize("graph_kind", [graph.DenseGraph, graph.SparseGraph])
def test_a_matrix_with_the_wrong_number_of_columns_is_an_error(graph_kind):
    s = graph.SignalDouble([1.0, 2.0])  # the graph has 3 nodes
    with pytest.raises(ValueError, match=r"columns|out of the shape"):  # (a COO triple is read as (size, size) unless it has a shape)
        s.mul(path(graph_kind).laplacian())
    with pytest.raises(ValueError, match="columns"):
        s.mul([[1.0, 2.0, 3.0]])
    assert s.to_list() == [1.0, 2.0]


@pytest.mark.parametrize(("graph_kind", "graph_signal"), [(graph.SparseGraph, graph.SparseGraphSignal), (graph.DenseGraph, graph.DenseGraphSignal)])
def test_a_signal_on_a_graph_keeps_the_graph_alive(graph_kind, graph_signal):
    gs = graph_signal(path(graph_kind), graph.SignalDouble([1.0, 2.0, 3.0]))  # the graph has no other name
    gc.collect()
    assert gs.graph.num_nodes == 3
    assert gs.graph.degrees().tolist() == [1.5, 4.0, 2.5]
    assert gs.signal.to_list() == [1.0, 2.0, 3.0]
    assert repr(gs).endswith("GraphSignal(num_nodes=3)")
    with pytest.raises(ValueError, match="does not match"):
        graph_signal(path(graph_kind), graph.SignalDouble([1.0]))  # the sizes differ
    with pytest.raises(TypeError):
        graph_signal(path(graph_kind), graph.SignalFloat([1.0, 2.0, 3.0]))


def test_nothing_imports_numpy_scipy_or_torch_even_when_they_are_installed():
    script = textwrap.dedent("""
        import sys
        from libgsp import graph
        g = graph.SparseGraph(3)
        g.set_edges([(0, 1, 1.5), (1, 2, 2.5)], directed=False)
        s = graph.Signal([1.0, None, 3.0])
        t = (s + s) * s
        t.values(); t.to_list(); t.compressed(); s.mul(g.laplacian()); s.mul(g.to_dense().laplacian()); s.mul([[1, 1, 1]])
        gs = graph.SparseGraphSignal(g, s)
        memoryview(s.values()); s.values().__dlpack__()
        print([m for m in ("numpy", "scipy", "torch") if m in sys.modules])
    """)
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=os.environ.copy(), check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


@pytest.mark.parametrize(("graph_kind", "graph_signal"), [(graph.SparseGraph, graph.SparseGraphSignal), (graph.DenseGraph, graph.DenseGraphSignal)])
def test_a_graph_signal_keeps_one_value_per_node(graph_kind, graph_signal):
    gs = graph_signal(path(graph_kind), graph.SignalDouble([1.0, 2.0, 3.0]))
    gs.signal.resize(10)  # a copy
    assert len(gs.signal) == 3
    with pytest.raises(ValueError, match="does not match"):
        gs.signal = graph.SignalDouble([1.0])
    gs.set_mask(0, False)
    gs.set(-1, 7.0)
    assert gs.signal.to_list() == [None, 2.0, 7.0]


def test_a_hidden_value_does_not_leave_the_signal():
    s = graph.SignalDouble([1.0, 2.0, 3.0])
    s.set_mask(1, False)
    assert graph.values(s).tolist() == [1.0, 0.0, 3.0]
    assert graph.masked(s).to_list() == [1.0, None, 3.0]
    s.set_mask(1, True)
    assert s.to_list() == [1.0, 2.0, 3.0]  # the signal itself was not changed
