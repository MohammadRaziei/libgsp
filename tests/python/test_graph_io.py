import pytest

from libgsp.graph import DenseGraph, Graph, SignalDouble, SignalFloat, SparseGraph, load_signals, save_signals


def edges(graph):
    return [(e.source, e.target, e.weight) for e in graph.edges()]


@pytest.mark.parametrize("suffix", ["graphml", "gsp"])
@pytest.mark.parametrize("kind", [SparseGraph, DenseGraph])
def test_round_trip(tmp_path, suffix, kind):
    graph = kind(3, directed=False)
    graph.set_edges([(0, 1, 0.5), (1, 2, 2.0)], directed=False)
    graph.set_names(["a", "b", "c"])
    path = tmp_path / f"graph.{suffix}"
    graph.save(path)
    loaded = kind.load(path)
    assert type(loaded) is kind
    assert not loaded.is_directed()
    assert edges(loaded) == edges(graph)
    assert loaded.names == graph.names


def test_base_load_is_sparse(tmp_path):
    path = str(tmp_path / "graph.gsp")
    DenseGraph(2).save(path)
    assert type(Graph.load(path)) is SparseGraph


def test_unknown_extension(tmp_path):
    with pytest.raises(ValueError):
        SparseGraph(1).save(tmp_path / "graph.txt")


@pytest.mark.parametrize("suffix", ["graphml", "gsp"])
def test_signals(tmp_path, suffix):
    path = tmp_path / f"graph.{suffix}"
    x = SignalDouble([1.0, None, 3.0])
    y = x.astype("float32")
    SparseGraph(3).save(path, signals=[x, y])
    signals = load_signals(path)
    assert signals.names == ["s0", "s1"]
    assert type(signals[0]) is SignalDouble and type(signals["s1"]) is SignalFloat
    assert signals[0].to_list() == [1.0, None, 3.0]

    SparseGraph(3).save(path, signals={"noisy": x})
    assert "noisy" in load_signals(path)


def test_astype():
    s = SignalFloat([1.0, 2.0])
    assert type(s.astype(float)) is SignalDouble
    assert type(s.astype("float32")) is SignalFloat
    with pytest.raises(TypeError):
        s.astype(int)


def test_signals_without_a_graph(tmp_path):
    path = tmp_path / "signals.gsp"
    save_signals(path, {"x": SignalDouble([1.0, None]), "y": SignalFloat([2.0, 3.0])})
    signals = load_signals(path)
    assert signals.names == ["x", "y"]
    assert signals["x"].to_list() == [1.0, None]
    assert type(signals["y"]) is SignalFloat
    with pytest.raises(ValueError):
        SparseGraph.load(path)
    with pytest.raises(ValueError):
        save_signals(tmp_path / "signals.graphml", [SignalDouble([1.0])])
    with pytest.raises(ValueError):
        save_signals(path, [SignalDouble([1.0]), SignalDouble([1.0, 2.0])])
    assert load_signals(path).names == ["x", "y"]
