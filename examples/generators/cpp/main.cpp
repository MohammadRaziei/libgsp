#include <cstdio>
#include <filesystem>
#include "libgsp/Graph.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/GraphPlot.h"

int main() {
    std::filesystem::create_directories("out");
    const auto g = gsp::graphs::Ring(12).build();
    std::printf("nodes: %d\n", static_cast<int>(g.numNodes()));

    gsp::Figure fig("Ring");
    auto& ax = fig.subplot(0);
    ax.graph(g);
    ax.saveSvg("out/ring.svg");
}
