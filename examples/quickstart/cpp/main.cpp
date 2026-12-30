#include <cstdio>
#include <filesystem>
#include "libgsp/Graph.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/GraphPlot.h"
#include "libgsp/spectral/PageRank.h"

int main() {
    std::filesystem::create_directories("out");
    gsp::SparseGraph g(6);
    g.setEdges({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 0}, {0, 3}}, false);

    const auto rank = gsp::PageRank(g).run();
    for (Eigen::Index i = 0; i < rank.size(); ++i) std::printf(i ? " %.3f" : "%.3f", rank[i]);
    std::printf("\n");

    gsp::Figure fig("PageRank");
    auto& ax = fig.subplot(0);
    ax.graph(g).setNodeSize(std::vector<double>(rank.data(), rank.data() + rank.size()));
    ax.saveSvg("out/graph.svg");
}
