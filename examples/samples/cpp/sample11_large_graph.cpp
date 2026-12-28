// Sample 11 - a large random graph in the WebGL viewer, to feel how rotating, zooming and hovering behave.
//
// Usage: sample11_large_graph [nodes = 2000] [mean degree = 10]     then open the address it prints (port 8085)
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "libgsp/Graph.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/FigureManager.h"
#include "libgsp/plotting/GraphPlot.h"

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 2000;
    const double degree = argc > 2 ? std::atof(argv[2]) : 10.0;
    if (n < 2 || degree <= 0 || degree >= n) {
        std::fprintf(stderr, "usage: %s [nodes >= 2] [0 < mean degree < nodes]\n", argv[0]);
        return 1;
    }

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };

    gsp::SparseGraph graph = gsp::graphs::ErdosRenyi(n, degree / (n - 1)).build<gsp::SparseGraph>();
    std::printf("graph and layout: %u nodes, %lu edges, %.1f s\n", graph.numNodes(),
                static_cast<unsigned long>(graph.edges().size()), seconds());

    gsp::Figure figure("large graph");
    gsp::Axis& ax = figure.subplot(0);
    ax.graph(graph);
    ax.setView("webgl");

    std::printf("figure ready: %.1f s\n", seconds());
    std::fflush(stdout);
    gsp::serve({figure}, 8085);
    return 0;
}
