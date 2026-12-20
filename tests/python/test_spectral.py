#!/bin/python3
"""The graph Fourier transforms from Python, with the standard library only (test_graph_numpy.py: the same with numpy and DLPack)."""
from __future__ import annotations

import array
import math
import os
import subprocess
import sys
import textwrap

import pytest

from libgsp import graph, spectral

KINDS = [graph.SparseGraph, graph.DenseGraph]


def ring(kind, n=12):
    """A ring of n vertices with a few chords: connected, irregular, symmetric."""
    g = kind(n)
    edges = [(i, (i + 1) % n, 1.0 + 0.1 * (i % 3)) for i in range(n)]
    if n > 6:
        edges += [(i, i + 5, 0.5) for i in range(0, n - 5, 7)]
    g.set_edges(edges, directed=False)
    return g


def sample(n):
    return [math.sin(0.7 * i) + 0.01 * (i * i % 7) for i in range(n)]


def norm(values):
    return math.sqrt(sum(v * v for v in values))


def close(a, b, tol=1e-9):
    assert len(a) == len(b)
    assert max((abs(x - y) for x, y in zip(a, b)), default=0.0) <= tol * max(1.0, norm(b))


# ---- the two classes, the builder, init ----------------------------------------------------------------------------------------------


def test_the_class_is_the_choice_and_either_kind_of_graph_goes_into_either_class():
    sparse, dense = ring(graph.SparseGraph), ring(graph.DenseGraph)
    for g in (sparse, dense):
        assert type(spectral.DenseGraphFourier(g)) is spectral.DenseGraphFourier
        assert type(spectral.SparseGraphFourier(g)) is spectral.SparseGraphFourier
        assert isinstance(spectral.DenseGraphFourier(g), spectral.GraphFourierTransform)
        assert isinstance(spectral.SparseGraphFourier(g), spectral.GraphFourierTransform)
    assert spectral.DenseGraphFourier(sparse).theta().tolist() == spectral.DenseGraphFourier(dense).theta().tolist()
    assert spectral.DenseGraphFourier(dense).size() == 12
    assert "size=12" in repr(spectral.DenseGraphFourier(dense))


@pytest.mark.parametrize("kind", KINDS)
def test_init_does_the_work_once_and_forward_does_it_if_you_did_not(kind):
    g = ring(kind, 9)
    f = spectral.DenseGraphFourier(g)
    assert f.size() == 9
    assert not f.is_initialized  # nothing computed yet
    assert f.init() is f  # the transform comes back, so calls chain
    basis = f.basis.tolist()
    assert f.init().basis.tolist() == basis  # idempotent
    assert f.is_initialized
    lazy = spectral.DenseGraphFourier(g)
    close(lazy.forward(sample(9)).tolist(), f.forward(sample(9)).tolist(), 1e-12)  # no init() call
    assert lazy.is_initialized
    s = spectral.SparseGraphFourier(g)
    assert s.init() is s
    assert s.reason  # the sparse engine has decided, and says why


def test_the_builder_of_the_sparse_engine_chains_and_comes_before_init():
    g = ring(graph.SparseGraph, 60)
    f = spectral.SparseGraphFourier(g)
    assert f.set_method("band").set_band_count(8).set_tolerance(1e-2).set_seed(5) is f
    assert f.set_memory_factor(10.0).set_time_budget_hours(1.0).set_positive_semidefinite(True) is f
    assert f.set_twin_reduction(False).set_exact_piece_size(24).set_band_degree(0).set_window_size(0) is f
    info = spectral.FourierInfo()
    assert f.init(info) is f
    assert info.method == spectral.FourierMethod.band
    with pytest.raises(RuntimeError):  # the settings come before init()
        f.set_tolerance(1e-3)


@pytest.mark.parametrize(
    ("setter", "value", "word"),
    [
        ("set_tolerance", 0.0, "tolerance"),
        ("set_tolerance", 1.0, "tolerance"),
        ("set_memory_factor", -1.0, "memory"),
        ("set_time_budget_hours", 0.0, "time"),
        ("set_exact_piece_size", -1, "piece"),
        ("set_band_count", 1, "band"),
        ("set_band_degree", -1, "degree"),
        ("set_window_size", -1, "window"),
    ],
)
def test_a_setting_that_cannot_be_used_is_refused_by_name(setter, value, word):
    f = spectral.SparseGraphFourier(ring(graph.SparseGraph, 20))
    with pytest.raises(ValueError, match="(?i)" + word):  # the message names the setting (as the C++ setter does)
        getattr(f, setter)(value)


def test_a_method_is_a_name_in_any_case_or_the_enum_and_dense_is_not_one_of_them():
    f = spectral.SparseGraphFourier(ring(graph.SparseGraph, 60))
    for given in ("band", "BAND", "Band", "shift-invert", "auto", spectral.FourierMethod.band):
        assert f.set_method(given) is f
    with pytest.raises(ValueError, match="auto, shift_invert or band"):
        f.set_method("nope")
    with pytest.raises(ValueError, match="auto, shift_invert or band"):  # the class is the choice: there is no "dense" method
        f.set_method("dense")
    with pytest.raises(TypeError):
        f.set_method(3)


def test_the_shift_is_a_name_or_the_enum_and_an_unknown_one_lists_the_right_ones():
    g = ring(graph.DenseGraph)
    reference = spectral.DenseGraphFourier(g, "normalized_laplacian").theta().tolist()
    assert spectral.DenseGraphFourier(g, spectral.ShiftType.normalized_laplacian).theta().tolist() == reference
    assert spectral.DenseGraphFourier(g, "Normalized-Laplacian").theta().tolist() == reference
    assert max(reference) <= 2.0 + 1e-12  # the spectrum of the normalized Laplacian is in [0, 2]
    with pytest.raises(ValueError, match="weights, laplacian, normalized_weights or normalized_laplacian"):
        spectral.DenseGraphFourier(g, "combinatorial")
    with pytest.raises(ValueError, match="weights, laplacian, normalized_weights or normalized_laplacian"):
        spectral.SparseGraphFourier(g, "combinatorial")


@pytest.mark.parametrize("engine", [spectral.DenseGraphFourier, spectral.SparseGraphFourier])
def test_a_graph_that_has_no_real_fourier_basis_is_refused(engine):
    g = graph.DenseGraph(3, directed=True)
    g.set_edges([(0, 1, 1.0)], directed=True)
    with pytest.raises(ValueError, match="symmetric"):
        engine(g, "weights")


def test_a_graph_is_what_goes_in():
    with pytest.raises(TypeError):
        spectral.DenseGraphFourier([[0.0]])
    with pytest.raises(TypeError):
        spectral.SparseGraphFourier(3)


# ---- the exact engine: the mathematics -------------------------------------------------------------------------------------------


def test_the_dense_engine_is_orthonormal_and_diagonalizes_the_laplacian():
    g = ring(graph.DenseGraph, 15)
    f = spectral.DenseGraphFourier(g)
    theta = f.theta()
    assert type(theta).__name__ == "Array"
    assert theta.tolist() == sorted(theta.tolist())  # ascending
    assert abs(theta.tolist()[0]) < 1e-12  # a connected graph: one zero eigenvalue
    assert f.spectral_order().tolist() == list(range(15))
    x = sample(15)
    xh = f.forward(x)
    assert abs(norm(xh.tolist()) - norm(x)) < 1e-12  # Parseval
    close(f.backward(xh).tolist(), x, 1e-12)  # round trip (an Array goes back in)
    # f(L) x does not depend on the basis: backward(theta .* forward(x)) is L x, which the signal can compute on its own
    filtered = f.backward([t * c for t, c in zip(theta.tolist(), xh.tolist())])
    close(filtered.tolist(), graph.SignalDouble(x).mul(g.laplacian()).values().tolist(), 1e-10)
    basis = f.basis
    assert list(basis.shape) == [15, 15]


def test_several_signals_at_once_are_the_columns_of_a_matrix():
    f = spectral.DenseGraphFourier(ring(graph.DenseGraph, 10))
    x, y = sample(10), [2 * v for v in sample(10)]
    columns = [[x[i], y[i]] for i in range(10)]  # rows i, columns (signals)
    spectrum = f.forward(columns)
    assert list(spectrum.shape) == [10, 2]
    close([spectrum[i, 0] for i in range(10)], f.forward(x).tolist())
    close([spectrum[i, 1] for i in range(10)], f.forward(y).tolist())
    back = f.backward(spectrum)
    close([back[i, 1] for i in range(10)], y, 1e-12)


def test_the_sparse_and_the_dense_engine_agree_on_a_spectral_filter():
    g = ring(graph.SparseGraph, 90)
    sp = spectral.SparseGraphFourier(g).set_method("shift_invert").set_tolerance(1e-9).init()
    de = spectral.DenseGraphFourier(g).init()
    x = sample(90)

    def heat(f):
        xh = f.forward(x).tolist()
        return f.backward([math.exp(-0.5 * t) * c for t, c in zip(f.theta().tolist(), xh)]).tolist()

    close(heat(sp), heat(de), 1e-6)
    close(sp.backward(sp.forward(x)).tolist(), x, 1e-8)


def test_the_band_frame_has_no_eigenvalues_and_more_coefficients_than_vertices():
    g = ring(graph.SparseGraph, 60)
    f = spectral.SparseGraphFourier(g).set_method("band").set_band_count(8).set_tolerance(1e-2)
    info = spectral.FourierInfo()
    f.forward(sample(60), info)
    assert info.method == spectral.FourierMethod.band
    assert f.theta().tolist() == []
    assert f.coefficient_count() > 60


# ---- the report: pass an info to the call --------------------------------------------------------------------------------------------


def test_an_info_is_empty_until_a_call_fills_it_and_is_read_only():
    info = spectral.FourierInfo()
    assert (info.n, info.kept, info.complete, info.reason) == (0, 0, False, "")
    assert "FourierInfo(method='auto', n=0" in repr(info)
    with pytest.raises(AttributeError):
        info.n = 3
    f = spectral.DenseGraphFourier(ring(graph.DenseGraph, 12))
    f.forward(sample(12))  # a call that is not given one leaves it alone
    assert info.n == 0


@pytest.mark.parametrize(
    "make",
    [
        lambda: spectral.DenseGraphFourier(ring(graph.DenseGraph, 40)),
        lambda: spectral.SparseGraphFourier(ring(graph.SparseGraph, 60)).set_method("band").set_band_count(8).set_tolerance(1e-2),
    ],
    ids=["dense", "sparse"],
)
def test_the_calls_fill_the_info_you_passed_for_either_engine_and_it_is_the_same_object(make):
    f = make()
    n = f.size()
    before = spectral.FourierInfo()
    f.init()  # the report is asked for, not kept: init() did not fill the one made before it
    assert before.n == 0
    info = spectral.FourierInfo()
    x = sample(n)
    xh = f.forward(x, info)  # passed, not returned: the object you kept is the one that was filled
    assert (info.n, info.complete) == (n, True)
    assert info.reason
    assert info.kept > 0
    back = spectral.FourierInfo()
    f.backward(xh, back)
    assert back.complete
    by_keyword = spectral.FourierInfo()
    f.forward(x, info=by_keyword)
    assert by_keyword.n == n
    f.forward(x, None)  # None: no report asked for
    # every kind of input takes one
    for given in (graph.SignalDouble(x), [[v, v] for v in x], memoryview(array.array("d", x))):
        report = spectral.FourierInfo()
        f.forward(given, report)
        assert report.n == n
    assert info.to_dict()["n"] == n


def test_the_info_of_init_is_the_decisions_before_any_forward():
    f = spectral.SparseGraphFourier(ring(graph.SparseGraph, 60))
    info = spectral.FourierInfo()
    f.init(info)
    assert info.n == 60
    assert info.reason == f.reason
    assert info.method == f.method
    dense = spectral.DenseGraphFourier(ring(graph.DenseGraph, 8))
    on_init = spectral.FourierInfo()
    dense.init(on_init)
    assert (on_init.n, on_init.kept, on_init.complete, on_init.psd) == (8, 8, True, True)
    assert on_init.lo >= -1e-12
    assert on_init.hi > on_init.lo
    assert "dense" in on_init.reason


def test_a_signal_on_a_graph_takes_an_info_too():
    g = ring(graph.DenseGraph, 10)
    f = spectral.DenseGraphFourier(g)
    info = spectral.FourierInfo()
    f.forward(graph.DenseGraphSignal(g, graph.SignalDouble(sample(10))), info)
    assert info.n == 10


def test_the_dense_class_has_no_method_because_there_is_nothing_to_decide_and_no_info_accessor():
    f = spectral.DenseGraphFourier(ring(graph.DenseGraph, 8))
    assert not hasattr(f, "method")
    assert not hasattr(f, "info")  # a report is asked for by passing an info to a call
    assert repr(f) == "DenseGraphFourier(size=8)"


# ---- what goes in and what comes out -----------------------------------------------------------------------------------------------


def test_a_signal_goes_in_and_a_signal_comes_out_and_a_masked_value_enters_as_zero():
    f = spectral.DenseGraphFourier(ring(graph.DenseGraph, 10))
    s = graph.SignalDouble(sample(10))
    s[3] = None
    spectrum = f.forward(s)
    assert type(spectrum) is graph.SignalDouble
    assert spectrum.to_list() == f.forward([0.0 if i == 3 else v for i, v in enumerate(sample(10))]).tolist()
    assert len(f.backward(spectrum)) == 10
    close(f.backward(spectrum).values().tolist(), [0.0 if i == 3 else v for i, v in enumerate(sample(10))], 1e-12)


@pytest.mark.parametrize(("kind", "graph_signal"), [(graph.SparseGraph, graph.SparseGraphSignal), (graph.DenseGraph, graph.DenseGraphSignal)])
def test_a_signal_on_a_graph_goes_in(kind, graph_signal):
    g = ring(kind, 10)
    f = spectral.DenseGraphFourier(g)
    gs = graph_signal(g, graph.SignalDouble(sample(10)))
    assert type(f.forward(gs)) is graph.SignalDouble
    assert f.forward(gs).to_list() == f.forward(sample(10)).tolist()
    other = graph_signal(ring(kind, 8), graph.SignalDouble(sample(8)))
    with pytest.raises(ValueError, match="different number of vertices"):
        f.forward(other)


def test_a_buffer_goes_in_with_its_strides_and_a_buffer_of_another_type_is_not_converted():
    f = spectral.DenseGraphFourier(ring(graph.DenseGraph, 6))
    x = sample(6)
    as_buffer = memoryview(array.array("d", x))
    close(f.forward(as_buffer).tolist(), f.forward(x).tolist(), 1e-14)
    strided = memoryview(array.array("d", [v for pair in zip(x, x) for v in pair]))[::2]  # every second value of a longer buffer
    close(f.forward(strided).tolist(), f.forward(x).tolist(), 1e-14)
    with pytest.raises(TypeError):
        f.forward(memoryview(array.array("f", x)))
    with pytest.raises(TypeError):
        f.forward(range(6))
    with pytest.raises(TypeError):
        f.forward(["a", "b", "c", "d", "e", "f"])


def test_a_size_that_does_not_fit_is_an_error_not_an_out_of_bounds_access():
    f = spectral.DenseGraphFourier(ring(graph.DenseGraph, 6))
    with pytest.raises(ValueError, match="rows"):
        f.forward([1.0, 2.0])
    with pytest.raises(ValueError, match="rows"):
        f.backward([1.0, 2.0])
    with pytest.raises(ValueError, match="samples"):
        f.forward(graph.SignalDouble([1.0, 2.0]))
    with pytest.raises(ValueError, match="samples"):
        f.backward(graph.SignalDouble([1.0, 2.0]))


def test_the_transform_belongs_to_the_matrix_it_was_made_from():
    g = ring(graph.DenseGraph, 8)
    f = spectral.DenseGraphFourier(g)
    before = f.theta().tolist()
    g.set_edges([(0, 1, 5.0)], directed=False)  # the graph changes later
    assert f.theta().tolist() == before
    assert spectral.DenseGraphFourier(g).theta().tolist() != before


# ---- no numpy -----------------------------------------------------------------------------------------------------------------------


def _run(script, **extra_env):
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], capture_output=True, text=True, env={**os.environ, **extra_env}, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_nothing_imports_numpy_scipy_or_torch_even_when_they_are_installed():
    out = _run("""
        import sys
        from libgsp import graph, spectral
        for kind in (graph.SparseGraph, graph.DenseGraph):
            g = kind(8)
            g.set_edges([(i, (i + 1) % 8, 1.0) for i in range(8)], directed=False)
            engines = [spectral.DenseGraphFourier(g)] + [spectral.SparseGraphFourier(g).set_method(m) for m in ("auto", "shift_invert", "band")]
            for f in engines:
                x = f.init().forward([float(i) for i in range(8)])
                f.backward(x); f.theta(); memoryview(x); x.__dlpack__()
                f.forward([float(i) for i in range(8)], spectral.FourierInfo())
        print([m for m in ("numpy", "scipy", "torch") if m in sys.modules])
    """)
    assert out == "[]"


def test_the_numpy_method_of_a_result_without_numpy_says_what_to_do():
    out = _run("""
        import sys
        sys.modules["numpy"] = None
        from libgsp import graph, spectral
        g = graph.DenseGraph(4)
        g.set_edges([(0, 1, 1.0), (1, 2, 1.0)], directed=False)
        try:
            spectral.DenseGraphFourier(g).theta().numpy()
        except ImportError as exc:
            print("NumPy is not installed" in str(exc))
    """)
    assert out == "True"
