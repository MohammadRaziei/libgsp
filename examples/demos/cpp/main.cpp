#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>
#include "libgsp/Graph.h"
#include "libgsp/filters/Filters.h"
#include "libgsp/filters/GraphFilter.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/FigureManager.h"
#include "libgsp/plotting/GraphPlot.h"
#include "libgsp/spectral/DenseGraphFourier.h"
#include "libgsp/spectral/PageRank.h"

int main() {
    auto& pages = gsp::FigureManager::instance("demos");
    pages.setView(gsp::IndexView::List);

    const auto sensor = gsp::graphs::Sensor(100).build();
    const Eigen::VectorXd rank = gsp::PageRank(sensor).run().array() - 0.01;  // PageRank minus its mean
    for (const auto& [title, style] : {std::pair{"Signal as stems", gsp::SignalStyle::Stem},
                                       std::pair{"Signal as node colors", gsp::SignalStyle::Color}}) {
        auto fig = pages.figure(title);
        fig.subplot(0).graph(sensor).setSignal(rank).setSignalStyle(style);
    }

    for (const bool directed : {false, true}) {
        gsp::SparseGraph g(12);
        g.setEdges({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 8}, {8, 9}, {9, 10}, {10, 11}, {11, 0}, {0, 6}, {3, 9}},
                   directed);
        auto fig = pages.figure(directed ? "Directed graph" : "Undirected graph");
        fig.subplot(0).graph(g);
    }

    // Low-pass filtering with a heat kernel (Chebyshev approximation, no eigendecomposition)
    const int n = 64;
    const auto ring = gsp::graphs::Ring(n).build();
    const Eigen::VectorXd nodes = Eigen::VectorXd::LinSpaced(n, 0, n - 1);
    Eigen::VectorXd clean(n), noisy(n);
    for (int i = 0; i < n; ++i) {
        clean[i] = std::sin(2 * std::acos(-1.0) * i / n);
        noisy[i] = clean[i] + 0.4 * std::sin(23.0 * i);
    }
    const gsp::filters::GraphFilter heat(ring.laplacian(), gsp::filters::Heat(5.0));
    const Eigen::VectorXd smooth = heat.apply(noisy);
    auto gft = gsp::DenseGraphFourier::fromGraph(ring.toDense());
    const Eigen::VectorXd spectrum = gft.forward(noisy);
    std::printf("error before: %.3f\n", (noisy - clean).norm() / std::sqrt(n));
    std::printf("error after: %.3f\n", (smooth - clean).norm() / std::sqrt(n));

    auto filtering = pages.figure("Filtering a noisy signal");
    filtering.subplot(0).line(nodes, noisy);
    filtering.subplot(0).line(nodes, smooth);
    auto spec = pages.figure("Graph spectrum");
    spec.subplot(0).stem(gft.theta(), spectrum.cwiseAbs());

    pages.saveDir("out");
    std::printf("figures: %d\n", static_cast<int>(pages.count()));
}
