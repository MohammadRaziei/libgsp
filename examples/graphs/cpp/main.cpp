#include <cstdio>
#include <filesystem>
#include "libgsp/Graph.h"

int main() {
    gsp::SparseGraph g(6);
    g.setEdges({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 0}, {0, 3}}, false);

    std::printf("nodes: %d\n", static_cast<int>(g.numNodes()));
    const auto d = g.degrees();
    std::printf("degrees:");
    for (Eigen::Index i = 0; i < d.size(); ++i) std::printf(" %.0f", d[i]);
    std::printf("\n");
}
