# Changelog

## [Unreleased]

### Added
- Pages embedded in another page report their theme to it (`gspThemeChanged`); the documentation site and its demos now switch together.
- `FigureManager.set_view` in Python.

## [0.2.0] - 2026-12-31

- Graph generator `Iran`: the map as a mesh, or as string art (`setStringArt`).

### Added (GSPBox ports)
- Filters `HalfCosine`, `Expwin`, `Simoncelli`, `Papadakis`; graphs `Comet`, `Spiral`; `lineGraph`; `modulate`, `localize`, `laplacianEigenmaps`.

### Changed
- Graphs are drawn with WebGL unless `set_view("svg")` is called. A browser without WebGL draws them on a 2D canvas, with
  the same rotate, zoom and node dragging.
- `set_view("svg")` on a graph is now a still picture (the SVG that C++ writes): no rotating, zooming or dragging;
  hovering a node or an edge still shows its values in the status bar.
- The save button of an interactive graph gives a PNG; `save_svg` gives the vector picture.

### Added
- Graph learning metrics: `stationarityRatio` next to `tcer`.
- A theme button (Auto / Light / Dark) on figure pages and the figure index; the choice is kept in the browser.
- A panel around figures (menu row, tool row, status bar with the values of a clicked node, edge or point); `set_navbar` turns it off.
- A redesigned figure manager page: one top bar, a grid of previews without the panel (default) or a compact list.
- `FigureManager::setView` and `serve(..., view=)` choose grid or list for the manager page.
- Figure pages stack their axes on narrow screens.
- `set_theme` for figures and axes and `serve(..., theme=)` in Python; a theme argument for `gsp::serve` and `FigureServer`.

### Changed
- `libgsp/learning/Tcer.h` is now `libgsp/learning/Metrics.h`.

### Fixed
- `GraphPlot.set_node_size` accepts an integer number of pixels.

## [0.1.0] - 2026-12-29

First release of libGSP. The only earlier upload, `0.0.0.dev0`, was a development placeholder.
The API is not frozen: before 1.0, a minor release may break it.

### Graphs and signals (C++17 and Python)
- Dense, sparse, edge-list and vertex graphs, directed or undirected, with coordinates and node names.
- Graph generators and layouts.
- Signals and signal sets, with saving and loading of graphs and signals.

### Analysis
- Graph Fourier transform (dense and sparse), spectral operators and PageRank.
- Graph learning from data, including log-degrees, L2-degrees and TCER.
- Geometry of point sets: bounding box, convex hull and Delaunay.

### C++ only for now
- Graph filters, signal reconstruction (including total variation), paths (BFS, Dijkstra, A*).
- Graph reduction: Kron reduction, spectral sparsification and graph pyramid.

### Plotting
- Figures with subplots: graphs, stems, lines and scatter plots.
- Interactive web viewer (SVG and WebGL) with rotate, zoom, node dragging and a hand tool that locks the nodes.
- One WebGL drawing path for small and large graphs, with the scene kept on the GPU while the camera moves.
- Self-contained HTML export, static SVG export, live-updating served figures and Jupyter display.

### Packaging
- Python 3.9 or newer. Matlab support is planned.
