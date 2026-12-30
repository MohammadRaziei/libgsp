import os

import libgsp as gsp

os.makedirs("out", exist_ok=True)

g = gsp.graph.SparseGraph(6)
g.set_edges([(i, (i + 1) % 6, 1.0) for i in range(6)] + [(0, 3, 1.0)], directed=False)

rank = gsp.spectral.pagerank(g)
print(" ".join(f"{v:.3f}" for v in rank))

fig = gsp.plot.Figure("PageRank")
ax = fig.subplot(0)
gp = ax.graph(g)
gp.set_node_size(rank)
ax.save_svg("out/graph.svg")
