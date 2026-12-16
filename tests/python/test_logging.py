from __future__ import annotations

import logging

import libgsp
from libgsp import graph


def test_cpp_log_reaches_python_logging(caplog):
    # C++ loggers live under "gsp" and `import libgsp` bridges them to Python's logging, under the same names.
    with caplog.at_level(logging.DEBUG, logger="gsp"):
        try:
            graph.SignalMask(3).set(10, True)
        except IndexError:
            pass
    assert any(r.name == "gsp.SignalMask" and r.levelno == logging.ERROR and "Invalid index 10" in r.getMessage()
               for r in caplog.records)


def test_python_level_controls_cpp(caplog):
    with caplog.at_level(logging.CRITICAL, logger="gsp"):
        try:
            graph.SignalMask(3).set(10, True)
        except IndexError:
            pass
    assert not caplog.records
    assert libgsp.__version__
