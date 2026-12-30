#include <cstdio>
#include <filesystem>
#include "libgsp/Graph.h"
#include "libgsp/io/GraphIO.h"

int main() {
    std::filesystem::create_directories("out");
    gsp::SparseGraph g(6);
    g.setEdges({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 0}, {0, 3}}, false);

    gsp::io::save(g, "out/ring.gsp");
    const auto loaded = gsp::io::load<gsp::SparseGraph>("out/ring.gsp");
    std::printf("nodes: %d\n", static_cast<int>(loaded.numNodes()));
}
