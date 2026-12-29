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
  <img src="https://img.shields.io/badge/Python-3.9%20|%203.10%20|%203.11-blue" />
  <img src="https://img.shields.io/badge/Matlab-Support%20Planned-orange" />
  <img src="https://img.shields.io/badge/JavaScript-WebGL-green" />
  <img src="https://img.shields.io/badge/License-MIT-purple" />
</p>

---

## 🚀 Introduction

**libGSP** is a **lightweight, high-performance library** for **Graph Signal Processing (GSP)**, built on top of the [Eigen](https://eigen.tuxfamily.org/) linear algebra library.  
It is designed to handle both **sparse** and **dense** graphs efficiently, from small research problems to **large-scale graphs** with millions of nodes.

With a modern **C++17 core**, bindings for **Python**, planned support for **Matlab**, and **JavaScript (WebGL)** visualization, libGSP offers a truly **multi-language ecosystem**.

---

## ✨ Key Features

- ⚡ **Eigen-based** → extremely fast, lightweight, and memory-efficient.  
- 🎼 **Graph Fourier Transform (GFT)** → spectral analysis on graphs made easy.  
- 🔗 **Supports sparse & dense graphs** with optimized operators.  
- 📈 **Graph Learning** → tools for machine learning on graph signals.  
- 🧪 **Graph generators** → builder classes in `gsp::graphs` (`WattsStrogatz(1000, 6, 0.1).setSeed(7).build()`): ring, circulant, grids, torus, hypercube, rook, Petersen, k-regular (Harary), trees, Erdős–Rényi, Barabási–Albert, Watts–Strogatz small-world, random regular, stochastic block model, random geometric, sensor / k-NN point-cloud graphs, swiss roll, two moons, sphere and more.  
- 🧭 **Paths and graph operations** → BFS, Dijkstra and A* (`libgsp/algorithms/Paths.h`; edge weights are read as costs), geometry of point sets (`libgsp/geometry/`: 2D/3D convex hull with area and volume, bounding box, 2D Delaunay triangulation), in-place `transformWeights` / `filterEdges` and `inducedSubgraph` (`libgsp/GraphOps.h`).  
- 🏗️ **Large-scale graph ready** → optimized for real-world big graphs.  
- 🌍 **Multi-language** → C++ core, Python bindings, Matlab interface (planned), and JavaScript (WebGL) visualization.  
- 🖼️ **Innovative visualization** → 2D (SVG) and 3D (WebGL) graph rendering, with no third-party JavaScript library.  
- 📥 **Data import from Gephi** → easy integration with graph datasets and visual models.  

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

To try a large graph from the C++ samples:

```bash
cmake -B build
cmake --build build --target sample11_large_graph
./build/sample11_large_graph 10000     # nodes; then open http://127.0.0.1:8085
```

---

## 📺 Demo


https://github.com/user-attachments/assets/81022c69-f564-4bbc-9af9-a8ca4ade7bb4



---

## 🛠️ Build & Test

### Build C++ core
```bash
cmake -B build 
cmake --build build 
ctest --test-dir build 
ctest --test-dir build --extra-verbose
```

### Python bindings

The release on PyPI is an old development placeholder, so install from the repository:

```bash
pip install git+https://github.com/MohammadRaziei/libgsp.git
```

(Matlab support is planned.)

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
with plot.serve([fig], block=False) as server:
    print(server.url)                 # open it in a browser
    for x in steps:
        gp.set_signal(x)              # the open page updates
        time.sleep(0.1)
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

<p align="center">
  <img src="https://github.com/MohammadRaziei/libgsp/raw/master/docs/images/under-construction.png" width="300px" alt="Under Construction" />
</p>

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
