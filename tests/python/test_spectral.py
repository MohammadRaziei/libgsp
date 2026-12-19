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


# ---- FourierOptions: the Parameter Object ---------------------------------------------------------------------------------------


def test_the_defaults_are_the_ones_of_the_engine():
    o = spectral.FourierOptions()
    assert o.method == spectral.FourierMethod.auto
    assert (o.tolerance, o.memory_factor, o.time_budget_hours, o.exact_piece_size, o.band_count) == (1e-3, 12.0, 2.0, 48, 16)
    assert (o.positive_semidefinite, o.twin_reduction, o.band_degree, o.window_size, o.seed) == (False, True, 0, 0, 0)


def test_options_are_keyword_only_and_immutable():
    with pytest.raises(TypeError):
        spectral.FourierOptions("band")
    o = spectral.FourierOptions(tolerance=1e-4)
    with pytest.raises(AttributeError):
        o.tolerance = 0.5
    assert o.tolerance == 1e-4


@pytest.mark.parametrize(
    ("bad", "word"),
    [
        ({"tolerance": 0.0}, "tolerance"),
        ({"tolerance": 1.0}, "tolerance"),
        ({"memory_factor": -1.0}, "memory"),
        ({"time_budget_hours": 0.0}, "time"),
        ({"exact_piece_size": -1}, "piece"),
        ({"band_count": 1}, "band"),
        ({"band_degree": -1}, "degree"),
        ({"window_size": -1}, "window"),
        ({"method": "magic"}, "unknown method"),
    ],
)
def test_a_setting_that_cannot_be_used_is_refused_when_the_options_are_made_and_the_message_names_it(bad, word):
    with pytest.raises(ValueError, match=word):
        spectral.FourierOptions(**bad)


def test_a_method_is_a_name_in_any_case_or_the_enum():
    for given in ("band", "BAND", "Band"):
        assert spectral.FourierOptions(method=given).method == spectral.FourierMethod.band
    assert spectral.FourierOptions(method="shift-invert").method == spectral.FourierMethod.shift_invert
    assert spectral.FourierOptions(method=spectral.FourierMethod.dense).method == spectral.FourierMethod.dense
    with pytest.raises(ValueError, match="auto, dense, shift_invert or band"):
        spectral.FourierOptions(method="nope")
    with pytest.raises(TypeError):
        spectral.FourierOptions(method=3)


def test_options_are_values_compared_hashed_printed_and_copied_with_replace():
    a = spectral.FourierOptions(method="band", seed=3)
    assert a == spectral.FourierOptions(method="band", seed=3)
    assert a != spectral.FourierOptions(method="band", seed=4)
    assert hash(a) == hash(spectral.FourierOptions(method="band", seed=3))
    assert {a: 1}[spectral.FourierOptions(method="band", seed=3)] == 1
    assert "method='band'" in repr(a)
    assert spectral.FourierOptions(**a.to_dict()) == a
    b = a.replace(tolerance=1e-5, seed=9)
    assert (b.tolerance, b.seed, b.method) == (1e-5, 9, spectral.FourierMethod.band)
    assert (a.tolerance, a.seed) == (1e-3, 3)  # a copy: the original is as it was
    with pytest.raises(TypeError, match="no setting"):
        a.replace(speed=3)
    with pytest.raises(ValueError, match="tolerance"):
        a.replace(tolerance=2.0)


# ---- the Factory and the Strategy ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "engine"), [(graph.DenseGraph, spectral.DenseGraphFourier), (graph.SparseGraph, spectral.SparseGraphFourier)])
def test_the_engine_is_the_natural_one_for_the_kind_of_graph(kind, engine):
    g = ring(kind)
    f = g.fourier()
    assert type(f) is engine
    assert isinstance(f, spectral.GraphFourier)
    assert type(spectral.fourier(g)) is engine
    assert spectral.graph_fourier is spectral.fourier
    assert f.size() == 12
    assert "size=12" in repr(f)


def test_the_options_choose_the_engine_for_either_kind_of_graph():
    as_dense = spectral.FourierOptions(method="dense")
    as_band = spectral.FourierOptions(method="band")
    assert type(ring(graph.SparseGraph).fourier("laplacian", as_dense)) is spectral.DenseGraphFourier
    assert type(ring(graph.DenseGraph).fourier("laplacian", as_band)) is spectral.SparseGraphFourier
    assert ring(graph.SparseGraph).fourier("laplacian", as_dense).method == spectral.FourierMethod.dense


def test_the_shift_is_a_name_or_the_enum_and_an_unknown_one_lists_the_right_ones():
    g = ring(graph.DenseGraph)
    reference = g.fourier("normalized_laplacian").theta().tolist()
    assert g.fourier(spectral.ShiftType.normalized_laplacian).theta().tolist() == reference
    assert g.fourier("Normalized-Laplacian").theta().tolist() == reference
    assert max(reference) <= 2.0 + 1e-12  # the spectrum of the normalized Laplacian is in [0, 2]
    with pytest.raises(ValueError, match="weights, laplacian, normalized_weights or normalized_laplacian"):
        g.fourier("combinatorial")


def test_a_graph_that_has_no_real_fourier_basis_is_refused():
    g = graph.DenseGraph(3, directed=True)
    g.set_edges([(0, 1, 1.0)], directed=True)
    with pytest.raises(ValueError, match="symmetric"):
        g.fourier("weights")


def test_the_two_kinds_of_graph_are_not_mixed_with_other_things():
    with pytest.raises(TypeError):
        spectral.fourier([[0.0]])


# ---- the exact engine: the mathematics -------------------------------------------------------------------------------------------


def test_the_dense_engine_is_orthonormal_and_diagonalizes_the_laplacian():
    g = ring(graph.DenseGraph, 15)
    f = g.fourier()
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
    f = ring(graph.DenseGraph, 10).fourier()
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
    exact = spectral.FourierOptions(method="shift_invert", tolerance=1e-9)
    sp = g.fourier("laplacian", exact)
    de = g.fourier("laplacian", spectral.FourierOptions(method="dense"))
    x = sample(90)

    def heat(f):
        xh = f.forward(x).tolist()
        return f.backward([math.exp(-0.5 * t) * c for t, c in zip(f.theta().tolist(), xh)]).tolist()

    close(heat(sp), heat(de), 1e-6)
    close(sp.backward(sp.forward(x)).tolist(), x, 1e-8)


def test_the_band_frame_has_no_eigenvalues_and_more_coefficients_than_vertices():
    g = ring(graph.SparseGraph, 60)
    f = g.fourier("laplacian", spectral.FourierOptions(method="band", band_count=8, tolerance=1e-2))
    f.forward(sample(60))
    assert f.info().method == spectral.FourierMethod.band
    assert f.theta().tolist() == []
    assert f.coefficient_count() > 60


def test_the_info_says_what_the_engine_decided():
    f = ring(graph.DenseGraph, 8).fourier()
    info = f.info()
    assert (info.method, info.n, info.kept, info.complete, info.psd) == (spectral.FourierMethod.dense, 8, 8, True, True)
    assert "dense" in info.reason
    assert info.to_dict()["kept"] == 8
    assert "FourierInfo(method='dense'" in repr(info)
    assert ring(graph.SparseGraph, 8).fourier().reason  # the sparse engine explains itself too


# ---- what goes in and what comes out -----------------------------------------------------------------------------------------------


def test_a_signal_goes_in_and_a_signal_comes_out_and_a_masked_value_enters_as_zero():
    f = ring(graph.DenseGraph, 10).fourier()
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
    f = g.fourier()
    gs = graph_signal(g, graph.SignalDouble(sample(10)))
    assert type(f.forward(gs)) is graph.SignalDouble
    assert f.forward(gs).to_list() == f.forward(sample(10)).tolist()
    other = graph_signal(ring(kind, 8), graph.SignalDouble(sample(8)))
    with pytest.raises(ValueError, match="different number of vertices"):
        f.forward(other)


def test_a_buffer_goes_in_with_its_strides_and_a_buffer_of_another_type_is_not_converted():
    f = ring(graph.DenseGraph, 6).fourier()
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
    f = ring(graph.DenseGraph, 6).fourier()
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
    f = g.fourier()
    before = f.theta().tolist()
    g.set_edges([(0, 1, 5.0)], directed=False)  # the graph changes later
    assert f.theta().tolist() == before
    assert g.fourier().theta().tolist() != before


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
            for method in ("auto", "dense", "shift_invert", "band"):
                f = g.fourier("laplacian", spectral.FourierOptions(method=method))
                x = f.forward([float(i) for i in range(8)])
                f.backward(x); f.theta(); f.info(); memoryview(x); x.__dlpack__()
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
            g.fourier().theta().numpy()
        except ImportError as exc:
            print("NumPy is not installed" in str(exc))
    """)
    assert out == "True"
