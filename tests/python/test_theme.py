"""The theme of figures and axes, and the theme button of their pages."""

from __future__ import annotations

import pytest

from libgsp import plot


def test_set_theme():
    figure = plot.Figure("F")
    axis = figure.subplot(0)
    axis.line([0, 1], [1, 0])
    axis.set_theme("light")
    figure.set_theme("dark")
    html = figure.render()
    assert '<html lang="en" data-theme="dark">' in html
    assert 'data-theme="light"' in html
    assert "gsp-theme-btn" in html


def test_unknown_theme():
    with pytest.raises(ValueError, match="theme must be"):
        plot.Figure().set_theme("blue")


def test_serve_theme():
    with plot.serve([plot.Figure()], port=0, block=False, theme="dark") as server:
        assert server.url.startswith("http")
