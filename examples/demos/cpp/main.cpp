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

    const auto sensor = gsp::graphs::Sensor(100).build();
    const auto pr = gsp::PageRank(sensor).run();
    std::vector<double> rank(pr.data(), pr.data() + pr.size());
    for (auto& v : rank) v -= 0.01;  // PageRank minus its mean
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
    std::vector<double> nodes(n);
    Eigen::VectorXd clean(n), noisy(n);
    for (int i = 0; i < n; ++i) {
        nodes[i] = i;
        clean[i] = std::sin(2 * std::acos(-1.0) * i / n);
        noisy[i] = clean[i] + 0.4 * std::sin(23.0 * i);
    }
    const gsp::filters::GraphFilter heat(ring.laplacian(), gsp::filters::Heat(5.0));
    const Eigen::VectorXd smooth = heat(noisy)[0].col(0);
    auto gft = gsp::DenseGraphFourier::fromGraph(ring.toDense());
    const Eigen::VectorXd spectrum = gft.forward(noisy);
    std::printf("error before: %.3f\n", (noisy - clean).norm() / std::sqrt(n));
    std::printf("error after: %.3f\n", (smooth - clean).norm() / std::sqrt(n));

    const auto list = [](const Eigen::VectorXd& v) { return std::vector<double>(v.data(), v.data() + v.size()); };
    auto filtering = pages.figure("Filtering a noisy signal");
    filtering.subplot(0).line(nodes, list(noisy));
    filtering.subplot(0).line(nodes, list(smooth));
    auto spec = pages.figure("Graph spectrum");
    spec.subplot(0).stem(list(gft.theta()), list(spectrum.cwiseAbs()));

    pages.saveDir("out");
    std::printf("figures: %d\n", static_cast<int>(pages.count()));
}
