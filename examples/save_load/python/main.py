import os

import libgsp as gsp

os.makedirs("out", exist_ok=True)

g = gsp.graph.SparseGraph(6)
g.set_edges([(i, (i + 1) % 6, 1.0) for i in range(6)] + [(0, 3, 1.0)], directed=False)

g.save("out/ring.gsp")
loaded = gsp.graph.SparseGraph.load("out/ring.gsp")
print("nodes:", loaded.num_nodes)
