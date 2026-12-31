"""The theme of figures and axes, and the theme button of their pages."""

from __future__ import annotations

import urllib.request

import pytest

from libgsp import graph, plot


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


def test_navbar_and_integer_node_size():
    figure = plot.Figure()
    figure.subplot(0).graph(graph.Ring(5).build()).set_node_size(6)
    assert 'id="gsp-nav"' in figure.render()
    assert 'id="gsp-nav"' not in figure.set_navbar(enabled=False).render()


def test_serve_view():
    with plot.serve([plot.Figure()], port=0, block=False, view="list") as server, urllib.request.urlopen(server.url) as page:
        assert 'data-default-view="list"' in page.read().decode()
    with pytest.raises(ValueError, match="view must be"):
        plot.serve([plot.Figure()], port=0, block=False, view="table")
