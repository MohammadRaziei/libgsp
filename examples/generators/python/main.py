import os

import libgsp as gsp

os.makedirs("out", exist_ok=True)

g = gsp.generators.Ring(12).build()
print("nodes:", g.num_nodes)

fig = gsp.plot.Figure("Ring")
ax = fig.subplot(0)
ax.graph(g)
ax.save_svg("out/ring.svg")
