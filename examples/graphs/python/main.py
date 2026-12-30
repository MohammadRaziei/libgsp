import os

import libgsp as gsp

os.makedirs("out", exist_ok=True)

g = gsp.graph.SparseGraph(6)
g.set_edges([(i, (i + 1) % 6, 1.0) for i in range(6)] + [(0, 3, 1.0)], directed=False)

print("nodes:", g.num_nodes)
print("degrees:", " ".join(f"{v:.0f}" for v in g.degrees()))
