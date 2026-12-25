// Sample 09 - the interactive plot viewer: toolbar, legend, zoom/pan, 3D camera.
//
// Builds three figures, writes each to an HTML file in the temp folder and serves them on port 8085:
//   1. a graph with a signal: 3D scene (drag = rotate, wheel = zoom), legend entry "signal"
//   2. a 2D line + scatter plot: wheel = zoom, drag = pan, double click = reset, legend with two entries
//   3. the same 2D plot with the toolbar and the legend switched off
#include <cmath>
#include <filesystem>
#include <iostream>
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

    // a random graph has no natural layout: the generator places the nodes with a spring layout (as networkx.draw)

    // gsp::DenseGraph graph(4);
    // graph.setEdges(edges);
    // graph.setCoords(coords);

    gsp::Figure graph_fig("graph");
    graph_fig.setSubplot(1, 2);
    {
        const int n = 100;
        double p = log(n)/n;
        gsp::SparseGraph graph = gsp::graphs::ErdosRenyi(n, p)
                                        .build<gsp::SparseGraph>();
        printf("graph: %u nodes, %lu edges\n", graph.numNodes(), graph.edges().size());

        gsp::Axis& ax = graph_fig.subplot(0);
        ax.graph(graph).setLabel("signal");  // legend text; unlabeled graphs show "signal" anyway
        ax.setView("webgl");  // 3D viewer (drag = rotate, wheel = zoom)
    }
    {
        std::vector<gsp::Edge> edges = {{0, 0}, {0, 1, 3}, {0, 2}, {1, 2}, {2, 3}};
        std::vector<gsp::Coord> coords = {{0, 0}, {2, 0}, {1, -1}, {3, -1}};
        gsp::Signal<double> signal = {-0.04, 0.31, 0.06, 0.39};
        gsp::DenseGraph graph(4);
        graph.setEdges(edges,false);
        graph.setCoords(coords);

        gsp::Axis& ax = graph_fig.subplot(1);
        ax.graph(graph, signal).setLabel("signal");  // legend text; unlabeled graphs show "signal" anyway
        ax.setView("svg");  // 3D viewer (drag = rotate, wheel = zoom)
    }

    // --- 2. 2D plot with two plots (2D viewer) ---
    std::vector<double> x, y;
    for (int i = 0; i <= 40; ++i) {
        x.push_back(i * 0.25);
        y.push_back(3.0 * std::sin(i * 0.25) + 1.0);
    }
    auto make_2d = [&](gsp::Axis& ax) {
        ax.setTitle("sin");
        ax.setXLabel("x");
        ax.setYLabel("y");
        ax.line(x, y).setLabel("3 sin(x) + 1");
        ax.scatter({1, 4, 7}, {3, -1, 3}).setLabel("samples");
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

    std::cout << "serving on http://localhost:8085\n";
    gsp::serve({graph_fig, line_fig, plain_fig}, 8085);
    return 0;
}
