"""Builds the README demo: heat diffusion removes noise from a signal on a sensor graph.

pip install libgsp numpy cairosvg pillow
"""
import io
import re

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import libgsp as gsp

g = gsp.generators.Sensor(220).set_seed(7).build()
coo = g.laplacian().tocoo()
rows, cols, values = (np.asarray(a) for a in (coo.rows, coo.cols, coo.data))
L = np.zeros((g.num_nodes, g.num_nodes))
L[rows, cols] = values
lam, U = np.linalg.eigh(L)

clean = U[:, 1] / np.abs(U[:, 1]).max()                 # a smooth signal on this graph
noisy = clean + np.random.default_rng(1).normal(0, 0.45, len(clean))


def frame(x, title):
    fig = gsp.plot.Figure("demo")
    ax = fig.subplot(0)
    gp = ax.graph(g)
    gp.set_signal(gsp.graph.Signal(x.tolist())).set_signal_style(gsp.plot.SignalStyle.COLOR)
    gp.set_node_scale(1.8)
    gp.set_colormap(gsp.plot.colormap.Coolwarm())
    gp.set_color_range(-1.2, 1.2)
    ax.save_svg("frame.svg")
    svg = open("frame.svg", encoding="utf-8").read()
    light = dict(re.findall(r"(--gsp-[\w-]+):(#[0-9a-f]{6})", svg.split("[data-theme=dark]")[0]))
    svg = re.sub(r"var\((--gsp-[\w-]+)[^)]*\)", lambda m: light.get(m[1], "#94a3b8"), svg)
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=720)
    rgba = Image.open(io.BytesIO(png)).convert("RGBA")
    img = Image.new("RGB", (rgba.width, rgba.height + 50), "white")
    img.paste(rgba, (0, 50), rgba)
    ImageDraw.Draw(img).text((20, 14), title, fill="black", font=ImageFont.load_default(size=22))
    return img


times = np.concatenate([[0], np.geomspace(0.02, 1.5, 24)])
frames = []
for t in times:
    x = U @ (np.exp(-t * lam) * (U.T @ noisy))           # heat kernel low-pass filter
    error = np.sqrt(np.mean((x - clean) ** 2))
    frames.append(frame(x, f"Heat diffusion  t = {t:.2f}   RMSE = {error:.3f}"))
    print(round(float(t), 2), round(float(error), 3))

durations = [1200] + [120] * (len(frames) - 2) + [1800]
frames[0].save("demo.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
