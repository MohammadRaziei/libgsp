import os

import libgsp as gsp

os.makedirs("out", exist_ok=True)

g = gsp.generators.Sensor(150).build()
rank = gsp.spectral.pagerank(g)
print("nodes:", g.num_nodes)

fig = gsp.plot.Figure("PageRank on a sensor graph")
fig.subplot(0).graph(g).set_signal(rank)
fig.save_html("out/demo.html")
