import os
import signal
import sys
import threading
import urllib.request

import pytest

from libgsp import graph, plot

connect = pytest.importorskip("websockets.sync.client").connect


def test_open_pages_follow_changes():
    g = graph.SparseGraph(3, directed=False)
    g.set_edges([(0, 1, 1.0), (1, 2, 1.0)], directed=False)
    fig = plot.Figure("before")
    gp = fig.subplot(0).graph(g, graph.SignalDouble([1.0, 2.0, 3.0]))
    with plot.serve([fig], port=0, block=False) as server:
        page = urllib.request.urlopen(server.url + "figure/1").read().decode()
        assert "/live" in page
        address = server.url.replace("http://", "ws://") + "figure/1/live"
        with connect(address, max_size=None) as socket:
            first = socket.recv(timeout=5)
            gp.set_signal([7.0, 8.0, 9.0])
            second = socket.recv(timeout=5)
            assert second != first
            fig.set_title("after")
            assert "after" in socket.recv(timeout=5)
            with pytest.raises(TimeoutError):  # nothing is sent without a change
                socket.recv(timeout=0.3)
    server.stop()  # again is harmless


def test_saved_pages_have_no_live_script(tmp_path):
    fig = plot.Figure()
    fig.save_html(str(tmp_path / "f.html"))
    assert "/live" not in (tmp_path / "f.html").read_text(encoding="utf-8")


def test_wait_returns_after_stop():
    server = plot.serve([plot.Figure()], port=0, block=False)
    threading.Timer(0.3, server.stop).start()
    server.wait()
    server.wait()  # already stopped


@pytest.mark.skipif(sys.platform == "win32", reason="needs SIGINT")
def test_wait_is_interrupted_by_ctrl_c():
    with plot.serve([plot.Figure()], port=0, block=False) as server:
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT)).start()
        with pytest.raises(KeyboardInterrupt):
            server.wait()
