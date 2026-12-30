#include <cstdio>
#include <filesystem>
#include <vector>
#include "libgsp/Graph.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/GraphPlot.h"
#include "libgsp/spectral/PageRank.h"

int main() {
    std::filesystem::create_directories("out");

    const auto g = gsp::graphs::Sensor(150).build();
    const auto rank = gsp::PageRank(g).run();
    std::printf("nodes: %d\n", static_cast<int>(g.numNodes()));

    gsp::Figure fig("PageRank on a sensor graph");
    fig.subplot(0).graph(g).setSignal(std::vector<double>(rank.data(), rank.data() + rank.size()));
    fig.saveHtml("out/demo.html");
}
