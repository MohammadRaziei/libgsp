// Sample 09 - the interactive plot viewer: toolbar, legend, zoom/pan, 3D camera.
//
// Builds three figures, writes each to an HTML file in the temp folder and serves them on port 8085:
//   1. a graph with a signal: 3D scene (drag = rotate, wheel = zoom), legend entry "signal"
//   2. a 2D line + scatter plot: wheel = zoom, drag = pan, double click = reset, legend with two entries
//   3. the same 2D plot with the toolbar and the legend switched off
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <vector>

#include "libgsp/Graph.h"
#include "libgsp/Signal.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/FigureManager.h"
#include "libgsp/plotting/GraphPlot.h"
#include "libgsp/plotting/Plot.h"
#include "libgsp/graphs/Generators.h"

namespace fs = std::filesystem;

int main() {
    // --- 1. graph with a signal (3D viewer) ---
    // std::vector<gsp::Edge> edges = {{0, 0}, {0, 1, 3}, {0, 2}, {1, 2}, {2, 3}};
    // std::vector<gsp::Coord> coords = {{0, 0}, {2, 0}, {1, -1}, {3, -1}};
    // gsp::Signal<double> signal = {-0.04, 0.31, 0.06, 0.39};
    // a random graph has no natural layout: the generator places the nodes with a spring layout (as networkx.draw)
    gsp::SparseGraph graph = gsp::graphs::ErdosRenyi(1'000, 0.1)
                                 .setLayout(gsp::layout::Spring().setSeed(1))
                                 .build<gsp::sparsematrix>();
    printf("graph: %u nodes, %lu edges\n", graph.numNodes(), graph.edges().size());

    // gsp::DenseGraph graph(4);
    // graph.setEdges(edges);
    // graph.setCoords(coords);

    gsp::Figure graph_fig("graph");
    {
        auto plot = std::make_shared<gsp::GraphPlot>(graph);
        plot->setLabel("signal");  // legend text; unlabeled graphs show "signal" anyway
        gsp::Axis& ax = graph_fig.subplot(0);
        ax.plot(plot);
        ax.setView("webgl");  // 3D viewer (drag = rotate, wheel = zoom)
    }

    // --- 2. 2D plot with two plots (2D viewer) ---
    std::vector<double> x, y;
    for (int i = 0; i <= 40; ++i) {
        x.push_back(i * 0.25);
        y.push_back(3.0 * std::sin(i * 0.25) + 1.0);
    }
    auto make_2d = [&](gsp::Axis& ax) {
        auto line = std::make_shared<gsp::LinePlot>(x, y);
        line->setLabel("3 sin(x) + 1");
        auto dots = std::make_shared<gsp::ScatterPlot>(std::vector<double>{1, 4, 7}, std::vector<double>{3, -1, 3});
        dots->setLabel("samples");
        ax.setTitle("sin");
        ax.setXLabel("x");
        ax.setYLabel("y");
        ax.plot(line);
        ax.plot(dots);
    };
    gsp::Figure line_fig("line 2D");
    make_2d(line_fig.subplot(0));

    // --- 3. same plot, no toolbar and no legend ---
    gsp::Figure plain_fig("plain 2D");
    {
        gsp::Axis& ax = plain_fig.subplot(0);
        make_2d(ax);
        ax.setToolbar(false);
        ax.setLegend(false);
    }

    for (gsp::Figure* fig : {&graph_fig, &line_fig, &plain_fig}) {
        const fs::path out = fs::temp_directory_path() / ("gsp-sample09-" + std::string(fig == &graph_fig ? "graph" : fig == &line_fig ? "line" : "plain") + ".html");
        fig->saveHtml(out.string());
        std::cout << "wrote " << out << "\n";
    }

    auto& manager = gsp::FigureManager::instance();
    manager.addFigure(std::make_shared<gsp::Figure>(std::move(graph_fig)));
    manager.addFigure(std::make_shared<gsp::Figure>(std::move(line_fig)));
    manager.addFigure(std::make_shared<gsp::Figure>(std::move(plain_fig)));
    std::cout << "serving on http://localhost:8085\n";
    manager.serve(8085);
    return 0;
}
