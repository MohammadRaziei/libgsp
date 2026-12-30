"""The SVG written by C++ (save_svg) is the reference: gsp.js must draw the same on a 2D canvas and with WebGL."""

from __future__ import annotations

import io
import os

import pytest
from libgsp.graph import DenseGraph

from libgsp.plot import Figure

sync_api = pytest.importorskip("playwright.sync_api")
Image = pytest.importorskip("PIL.Image")
ImageChops = pytest.importorskip("PIL.ImageChops")

WIDTH, HEIGHT = 800, 500
FILL_PAGE = """() => {
    const box = document.querySelector('.gsp-stage canvas').parentElement;
    box.style.cssText = 'position:fixed;left:0;top:0;width:800px;height:500px;z-index:999;background:#fff';
}"""
NO_WEBGL = """const real = HTMLCanvasElement.prototype.getContext;
HTMLCanvasElement.prototype.getContext = function (kind, o) { return kind === 'webgl' ? null : real.call(this, kind, o); };"""


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            # GSP_CHROMIUM: path of an installed Chrome/Chromium, where Playwright cannot download its own
            chromium = p.chromium.launch(executable_path=os.environ.get("GSP_CHROMIUM"))
        except sync_api.Error as error:
            pytest.skip(f"chromium is not available: {error}")
        yield chromium
        chromium.close()


def screenshot(page):
    image = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    image.paste(
        (255, 255, 255), (680, 0, WIDTH, 100)
    )  # the legend is HTML in the page, SVG in the file
    return image


@pytest.mark.parametrize("renderer", ["canvas", "webgl"])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize(
    ("azimuth", "elevation", "zoom"), [(-20, 35, 1.0), (0, 90, 1.0), (135, 15, 1.6)]
)
def test_save_svg_matches_html(
    tmp_path, browser, renderer, directed, azimuth, elevation, zoom
):
    graph = DenseGraph(4)
    graph.set_edges(
        [(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0), (2, 1, 1.0), (2, 3, 1.0)],
        directed=directed,
    )
    figure = Figure("parity")
    axis = figure.subplot(0)
    axis.graph(graph)
    axis.set_camera(azimuth, elevation).set_zoom(zoom)
    html, svg = tmp_path / "plot.html", tmp_path / "plot.svg"
    figure.save_html(str(html))
    axis.save_svg(str(svg))

    page = browser.new_page(
        viewport={"width": WIDTH, "height": HEIGHT}, color_scheme="light"
    )
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    if renderer == "canvas":
        page.add_init_script(NO_WEBGL)
    page.goto(html.as_uri())
    page.wait_for_timeout(1000)
    page.evaluate(FILL_PAGE)
    page.wait_for_timeout(200)
    live = screenshot(page)
    markup = svg.read_text()
    page.set_content(
        "<style>body{margin:0;background:#fff}svg{display:block;width:800px;height:500px}</style>"
        + markup[markup.index("<svg") :]
    )
    saved = screenshot(page)
    page.close()

    assert not errors
    difference = (
        ImageChops.difference(live, saved)
        .convert("L")
        .point(lambda v: 255 if v > 40 else 0)
    )
    fraction = difference.histogram()[255] / (WIDTH * HEIGHT)
    print(renderer, directed, azimuth, elevation, zoom, fraction)
    assert fraction < 0.005
