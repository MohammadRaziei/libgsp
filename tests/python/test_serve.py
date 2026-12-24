import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from libgsp import plot

SERVER = """
import sys
from libgsp import plot
fig = plot.Figure("served")
fig.subplot(0).line([0, 1], [1, 0])
plot.serve([fig], port=int(sys.argv[1]))
print("stopped")
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(sys.platform == "win32", reason="needs to send SIGINT to a child")
def test_serve_answers_and_stops_on_ctrl_c():
    port = free_port()
    child = subprocess.Popen([sys.executable, "-c", SERVER, str(port)], stdout=subprocess.PIPE, text=True)
    try:
        for _ in range(100):
            try:
                body = urllib.request.urlopen(f"http://127.0.0.1:{port}/figure/1", timeout=1).read().decode()
                break
            except OSError:
                time.sleep(0.05)
        else:
            pytest.fail("the server never answered")
        assert "served" in body
        child.send_signal(signal.SIGINT)
        out, _ = child.communicate(timeout=10)
        assert child.returncode == 0 and "stopped" in out
    finally:
        child.kill()


def test_serve_raises_when_the_port_is_taken():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(RuntimeError):
            plot.serve([plot.Figure()], port=s.getsockname()[1])
