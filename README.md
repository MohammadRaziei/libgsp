<p align="center">
  <a href="https://github.com/mohammadraziei/libgsp">
    <img src="https://github.com/MohammadRaziei/libgsp/raw/master/docs/images/libgsp-logo-sq.svg" width="120px" alt="libGSP Logo">
  </a>
</p>

<h2 align="center">libGSP</h2>
<h4 align="center">A High-Performance Graph Signal Processing Library</h4>
<h5 align="center">Lightweight · Multi-language · Innovative Visualization</h5>

<p align="center">
  <a href="https://github.com/mohammadraziei/libgsp"><img src="https://img.shields.io/static/v1?label=mohammadraziei&message=libgsp&color=white&logo=github"></a>
  <a href="https://github.com/mohammadraziei/libgsp/forks"><img src="https://img.shields.io/github/forks/mohammadraziei/libgsp?style=social"></a>
  <a href="https://github.com/mohammadraziei/libgsp/issues"><img src="https://img.shields.io/github/issues/mohammadraziei/libgsp"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C++-17-blue" />
  <img src="https://img.shields.io/badge/Python-3.9%E2%80%933.14-blue" />
  <img src="https://img.shields.io/badge/Matlab-Support%20Planned-orange" />
  <img src="https://img.shields.io/badge/JavaScript-WebGL-green" />
  <img src="https://img.shields.io/badge/License-BSD--3--Clause-purple" />
</p>

---

## 🚀 Introduction

**libGSP** is a **lightweight, high-performance library** for **Graph Signal Processing (GSP)**, built on top of the [Eigen](https://eigen.tuxfamily.org/) linear algebra library.  
It is designed to handle both **sparse** and **dense** graphs efficiently, from small research problems to **large-scale graphs**.

It has a **C++17 core**, **Python** bindings and a **JavaScript (WebGL)** viewer.

---

## ✨ Key Features

- ⚡ **Eigen-based** → extremely fast, lightweight, and memory-efficient.  
- 🎼 **Graph Fourier Transform (GFT)** → spectral analysis on graphs made easy.  
- 🔗 **Supports sparse & dense graphs** with optimized operators.  
- 📈 **Graph Learning** → tools for machine learning on graph signals.  
- 🧪 **Graph generators** → deterministic, random and point-cloud graphs through builder classes in `gsp::graphs` (full list below).
- 🧭 **Paths and graph operations** → BFS, Dijkstra and A* (`libgsp/algorithms/Paths.h`; edge weights are read as costs), geometry of point sets (`libgsp/geometry/`: 2D/3D convex hull with area and volume, bounding box, 2D Delaunay triangulation), in-place `transformWeights` / `filterEdges` and `inducedSubgraph` (`libgsp/GraphOps.h`).  
- 🏗️ **Large-scale graph ready** → optimized for real-world big graphs.  
- 🌍 **Multi-language** → C++ core, Python bindings and a JavaScript (WebGL) viewer.  
- 🖼️ **Innovative visualization** → 2D (SVG) and 3D (WebGL) graph rendering, with no third-party JavaScript library.  
- 📥 **Data import from Gephi** → easy integration with graph datasets and visual models.

<details>
<summary>Available graph generators</summary>

Ring, circulant, grids, torus, hypercube, rook, Petersen, k-regular (Harary), trees, Erdős–Rényi, Barabási–Albert, Watts–Strogatz, random regular, stochastic block model, random geometric, sensor / k-NN point-cloud graphs, swiss roll, two moons, sphere and more.

```cpp
gsp::graphs::WattsStrogatz(1000, 6, 0.1).setSeed(7).build();
```

</details>

---

## 📦 Installation

```bash
pip install libgsp
```

To install the latest code from the repository:

```bash
pip install git+https://github.com/MohammadRaziei/libgsp.git
```

---

## ⚡ Quick Start

```python
from libgsp import plot, spectral
from libgsp.graph import SparseGraph

g = SparseGraph(6)
g.set_edges([(i, (i + 1) % 6, 1.0) for i in range(6)] + [(0, 3, 1.0)])

fig = plot.Figure("PageRank")
ax = fig.subplot(0).set_view("webgl")
gp = ax.graph(g)
gp.set_node_size(spectral.pagerank(g))

fig.save_html("graph.html")   # a self-contained interactive page
ax.save_svg("graph.svg")      # a static picture, no browser needed
```

In a Jupyter notebook, end a cell with `fig` to show it in place.

In the viewer, drag to rotate, scroll to zoom, or drag a node to move it. Turn on the hand tool in the toolbar to lock the nodes while you rotate.

---

## 📺 Demo

Heat diffusion removes noise from a signal on a 220-node sensor graph. The RMSE against the clean signal drops from 0.418 to 0.066.

<p align="center">
  <img src="https://github.com/MohammadRaziei/libgsp/raw/master/docs/images/demo-denoising.gif" width="720" alt="A noisy signal on a sensor graph becoming smooth under heat diffusion" />
</p>

The graph is drawn by libGSP; the filter is a few lines of NumPy. Source: [`demo_denoising.py`](examples/samples/python/demo_denoising.py).

---

## 🛠️ Build & Test

The third-party libraries are git submodules, so clone them too:

```bash
git clone --recurse-submodules https://github.com/MohammadRaziei/libgsp.git
cd libgsp
```

### C++ core

```bash
cmake -B build
cmake --build build
ctest --test-dir build
```

### Browser tests

```bash
pip install ".[browser]" pytest
playwright install chromium    # or set GSP_CHROMIUM to an installed Chrome/Chromium
pytest -rs tests/python/test_webgl.py tests/python/test_svg_parity.py
```

---

## Saving and loading

Graphs are saved as `.graphml` (exchange with other tools) or `.gsp` (binary), chosen by the extension.
Named signals are saved along with a graph, or alone in a `.gsp` file.

```python
from libgsp.graph import SparseGraph, Signal, save_signals, load_signals

g = SparseGraph(6)
g.set_edges([(i, (i + 1) % 6, 1.0) for i in range(6)])
x = Signal([1.0] * 6)
y = Signal([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

g.save("a.gsp", signals={"noisy": x, "clean": y})
g = SparseGraph.load("a.gsp")
save_signals("s.gsp", [x, y])      # signals without a graph
signals = load_signals("a.gsp")    # signals[0], signals["clean"]
```

```cpp
gsp::io::save(graph, "a.gsp", {x, y});
auto g = gsp::io::load<gsp::SparseGraph>("a.gsp");
gsp::io::saveSignals("s.gsp", {x, y});
auto signals = gsp::io::loadSignals("a.gsp");   // signals[0], signals["s1"]
```

## Live figures

A served page follows later changes of its figure; the camera of a graph view is kept.

```python
import time
from libgsp import plot
from libgsp.graph import SparseGraph, Signal

g = SparseGraph(6)
g.set_edges([(i, (i + 1) % 6, 1.0) for i in range(6)])

fig = plot.Figure("Live")
gp = fig.subplot(0).graph(g)

with plot.serve([fig], block=False) as server:
    print(server.url)                 # open it in a browser
    for k in range(100):
        gp.set_signal(Signal([float((i + k) % 6) for i in range(6)]))
        time.sleep(0.1)               # the open page updates
    server.wait()                     # until Ctrl+C
```

In C++ this is `gsp::FigureServer`; the blocking `gsp::serve` updates its pages too.

---

## 🔮 Roadmap

* [x] C++17 core library (Eigen-based)
* [x] Graph Fourier Transform & spectral operations
* [x] Python bindings
* [ ] Matlab interface (planned)
* [x] JavaScript/WebGL graph viewer
* [ ] Import/export for more graph data formats
* [ ] Tutorials & educational notebooks

---

## 👷 Project Status

libGSP is **actively under development**. Contributions, feedback, and feature requests are very welcome!

---

## 📚 License

This project is licensed under the **BSD 3-Clause License**.

You are free to use, modify, and redistribute this software for any purpose,
including commercial and academic use, provided that the copyright notice and
this license are retained.

If you use this software in **academic research** or publish work that is based
on it, please **cite the original author**.  
A recommended citation is provided in the `CITATION.cff` file.

This software is provided *"as is"*, without warranty of any kind.

---

## 🙌 Acknowledgments

* Built on top of the powerful [Eigen](https://eigen.tuxfamily.org/) library.
* Inspired by the growing **Graph Signal Processing** research community.
