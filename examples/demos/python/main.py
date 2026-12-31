import math

import libgsp as gsp

Style = gsp.plot.SignalStyle
pages = gsp.plot.FigureManager.instance("demos")
pages.set_view("list")


def graph_page(title, g, signal=None, style=Style.AUTO):
    plot = pages.figure(title).subplot(0).graph(g)
    if signal is not None:
        plot.set_signal(signal).set_signal_style(style)


sensor = gsp.generators.Sensor(100).build()
rank = [v - 0.01 for v in gsp.spectral.pagerank(sensor)]  # PageRank minus its mean
graph_page("Signal as stems", sensor, rank, Style.STEM)
graph_page("Signal as node colors", sensor, rank, Style.COLOR)

edges = [(i, (i + 1) % 12, 1.0) for i in range(12)] + [(0, 6, 1.0), (3, 9, 1.0)]
for title, directed in (("Undirected graph", False), ("Directed graph", True)):
    g = gsp.graph.SparseGraph(12)
    g.set_edges(edges, directed=directed)
    graph_page(title, g)

# Low-pass filtering with a heat kernel (Chebyshev approximation, no eigendecomposition)
n = 64
ring = gsp.generators.Ring(n).build()
clean = [math.sin(2 * math.pi * i / n) for i in range(n)]
noisy = [c + 0.4 * math.sin(23 * i) for i, c in enumerate(clean)]
smooth = gsp.filters.GraphFilter(ring.laplacian(), gsp.filters.Heat(5.0))(noisy)
gft = gsp.spectral.DenseGraphFourier(ring.to_dense())
spectrum = gft.forward(noisy)


def error(x):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(x, clean)) / n)


print(f"error before: {error(noisy):.3f}")
print(f"error after: {error(smooth):.3f}")

nodes = [float(i) for i in range(n)]
ax = pages.figure("Filtering a noisy signal").subplot(0)
ax.line(nodes, noisy)
ax.line(nodes, list(smooth))
ax = pages.figure("Graph spectrum").subplot(0)
ax.stem(list(gft.theta()), [abs(v) for v in spectrum])

pages.save_dir("out")
print("figures:", pages.count())
