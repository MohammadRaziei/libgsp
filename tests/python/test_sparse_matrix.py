import pytest

from libgsp import graph, plot


def path():
    g = graph.SparseGraph(3)
    g.set_edges([(0, 1, 1.5), (1, 2, 2.5)], directed=False)
    return g


def test_sparse_array_fields():
    m = path().laplacian()
    assert m.format in ("csr", "csc") and m.shape == (3, 3) and m.nnz == 7
    coo = m.tocoo()
    assert len(coo.rows.tolist()) == len(coo.cols.tolist()) == len(coo.data.tolist()) == 7


def test_signal_times_sparse_matrix():
    s = graph.SignalDouble([1.0, 1.0, 1.0])
    assert s.mul(path().laplacian()).to_list() == [0.0, 0.0, 0.0]


def test_signal_times_scipy_matrix():
    sparse = pytest.importorskip("scipy.sparse")
    a = sparse.csr_matrix([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [1.0, 0.0, 0.0]])
    s = graph.SignalDouble([1.0, 2.0, 3.0])
    assert s.mul(a).to_list() == s.mul(a.tocsc()).to_list() == [4.0, 9.0, 1.0]


def test_to_scipy():
    pytest.importorskip("scipy")
    assert path().laplacian().to_scipy().toarray()[1].tolist() == [-1.5, 4.0, -2.5]


def test_save_takes_numpy(tmp_path):
    np = pytest.importorskip("numpy")
    path().save(tmp_path / "a.gsp", signals={"x": np.arange(3.0)})
    assert graph.load_signals(tmp_path / "a.gsp")["x"].to_list() == [0.0, 1.0, 2.0]


def test_colormap_class_or_instance():
    p = plot.Figure("t").subplot(0).graph(path())
    p.set_colormap(plot.colormap.Jet).set_colormap(plot.colormap.Jet())
    with pytest.raises(TypeError):
        p.set_colormap("jet")


def test_matmul_with_a_dense_vector_and_matrix():
    np = pytest.importorskip("numpy")
    m = path().laplacian()
    assert (m @ np.array([1.0, 2.0, 3.0])).tolist() == [-1.5, -1.0, 2.5]
    x = np.arange(6.0).reshape(3, 2)
    assert (m @ x).tolist() == [[-3.0, -3.0], [-2.0, -2.0], [5.0, 5.0]]
