"""The WebGL view of gsp.js: it draws what the SVG view draws, keeps the scene on the GPU, and can lock nodes."""

from __future__ import annotations

import io
import os

import pytest
from libgsp.graph import DenseGraph

from libgsp.plot import Figure

sync_api = pytest.importorskip("playwright.sync_api")
Image = pytest.importorskip("PIL.Image")
ImageChops = pytest.importorskip("PIL.ImageChops")

COUNT_UPLOADS = """
    window.uploads = 0;
    const send = WebGLRenderingContext.prototype.bufferData;
    WebGLRenderingContext.prototype.bufferData = function (...args) { window.uploads++; return send.apply(this, args); };
"""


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


NO_WEBGL = """const real = HTMLCanvasElement.prototype.getContext;
HTMLCanvasElement.prototype.getContext = function (kind, o) { return kind === 'webgl' ? null : real.call(this, kind, o); };"""


def open_figure(browser, tmp_path, view):  # "webgl", "canvas" (no WebGL in the browser) or "svg"
    graph = DenseGraph(4)
    graph.set_edges(
        [(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0), (2, 1, 1.0), (2, 3, 1.0)], directed=True
    )
    figure = Figure("webgl")
    axis = figure.subplot(0)
    axis.graph(graph)
    if view == "svg":
        axis.set_view(view)
    html = tmp_path / f"{view}.html"
    figure.save_html(str(html))

    page = browser.new_page(viewport={"width": 900, "height": 700}, color_scheme="light")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.add_init_script(NO_WEBGL if view == "canvas" else COUNT_UPLOADS)
    page.goto(html.as_uri())
    page.wait_for_timeout(1000)
    if view == "webgl" and not page.evaluate(
        "!!document.createElement('canvas').getContext('webgl')"
    ):
        pytest.skip("WebGL is not available")
    return page, errors


def stage(page):
    return page.locator(".gsp-stage")


def shot(page):
    page.mouse.move(0, 0)
    return Image.open(io.BytesIO(stage(page).screenshot())).convert("RGB")


def differing(a, b):
    """Fraction of pixels that are clearly different."""
    mask = ImageChops.difference(a, b).convert("L").point(lambda v: 255 if v > 40 else 0)
    return mask.histogram()[255] / (mask.width * mask.height)


def test_webgl_draws_what_canvas_draws(tmp_path, browser):
    images = []
    for view in ("canvas", "webgl"):
        page, errors = open_figure(browser, tmp_path, view)
        page.add_style_tag(content=".gsp-note { display: none }")  # the message is not part of the drawing
        images.append(shot(page))
        assert not errors
        page.close()
    print("canvas/webgl difference:", differing(*images))
    assert differing(*images) < 0.0025  # without the edges it is about 0.004


def test_camera_moves_do_not_upload_the_scene(tmp_path, browser):
    page, errors = open_figure(browser, tmp_path, "webgl")
    before = page.evaluate("window.uploads")
    assert before > 0
    image = shot(page)
    stage(page).hover(position={"x": 5, "y": 5})
    page.mouse.wheel(0, -200)
    page.wait_for_timeout(300)
    assert differing(image, shot(page)) > 0.001  # the camera did move
    assert page.evaluate("window.uploads") == before
    assert not errors
    page.close()


@pytest.mark.parametrize("view", ["canvas", "webgl"])
def test_hand_tool_rotates_instead_of_dragging_a_node(tmp_path, browser, view):
    def drag(locked, on_node):
        page, errors = open_figure(browser, tmp_path, view)
        if locked:
            page.click('button[title^="Lock"]')
        box = stage(page).bounding_box()
        # the empty start point is well inside the rounded corner of the stage
        start = node_position if on_node else (box["x"] + 40, box["y"] + box["height"] - 40)
        page.mouse.move(*start)
        page.mouse.down()
        page.mouse.move(start[0] + 60, start[1] - 20, steps=4)
        page.mouse.up()
        image = shot(page)
        assert not errors
        page.close()
        return image

    # find a node: the pointer cursor shows over one
    page, _ = open_figure(browser, tmp_path, view)
    box = stage(page).bounding_box()
    node_position = None
    for y in range(int(box["y"]) + 60, int(box["y"] + box["height"]) - 60, 6):
        for x in range(int(box["x"]) + 60, int(box["x"] + box["width"]) - 160, 6):
            page.mouse.move(x, y)
            if page.evaluate("document.querySelector('.gsp-stage').style.cursor") == "pointer":
                node_position = (x, y)
                break
        if node_position:
            break
    page.close()
    assert node_position, "no node found under the pointer"

    assert differing(drag(True, True), drag(True, False)) < 0.001  # both only rotate
    assert differing(drag(False, True), drag(True, True)) > 0.001  # unlocked moves the node


def test_svg_view_is_still_but_tells_what_is_under_the_pointer(tmp_path, browser):
    page, errors = open_figure(browser, tmp_path, "svg")
    assert page.locator(".gsp-bar, canvas").count() == 0
    assert page.locator(".gsp-tools").is_hidden()
    assert page.locator("g.gsp-scene-g circle").count() == 4
    assert page.locator("g.gsp-legend").count() == 1
    picture = page.locator(".gsp-stage svg").inner_html()
    for circle in page.locator("g.gsp-scene-g circle").all():
        box = circle.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        status = page.locator(".gsp-status").inner_text()
        assert "degree" in status and circle.locator("title").text_content() in status
    page.mouse.down()
    page.mouse.move(10, 10, steps=4)
    page.mouse.up()
    page.mouse.wheel(0, -200)
    assert page.locator(".gsp-stage svg").inner_html() == picture  # nothing moves
    assert not errors
    page.close()
