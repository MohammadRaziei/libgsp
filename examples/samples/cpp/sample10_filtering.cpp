//
// Filtering, denoising, reconstruction and Kron reduction on a sensor graph.
// The SVG files are written to the temporary directory.
//

#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "libgsp/Graph.h"
#include "libgsp/GraphSvg.h"
#include "libgsp/Signal.h"
#include "libgsp/filters/GraphFilter.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/reconstruction/Reconstructor.h"
#include "libgsp/reconstruction/TotalVariation.h"
#include "libgsp/reduction/KronReduction.h"

namespace fs = std::filesystem;

int main() {
    const auto graph = gsp::graphs::Sensor(200).setSeed(1).build();
    const auto L = graph.laplacian();
    const Eigen::Index n = L.rows();

    const auto save = [](const gsp::SparseGraph& g, const Eigen::VectorXd& x, const std::string& name) {
        const fs::path path = fs::temp_directory_path() / name;
        gsp::GraphSvg(g, gsp::Signal<double>(x)).save(path.string());
        std::cout << "  saved " << path.string() << "\n";
    };

    // two clusters with a sharp jump between them, plus noise
    Eigen::VectorXd clean(n);
    for (Eigen::Index i = 0; i < n; ++i)
        clean(i) = graph.coord(static_cast<uint32_t>(i)).x() < 0.5 ? -1.0 : 1.0;

    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, 0.3);
    Eigen::VectorXd noisy = clean;
    for (Eigen::Index i = 0; i < n; ++i) noisy(i) += noise(rng);

    const auto rmse = [&](const Eigen::VectorXd& x) { return (x - clean).norm() / std::sqrt(static_cast<double>(n)); };

    // 1) denoising: a smoothing filter against total variation
    const gsp::filters::GraphFilter lowpass(L, gsp::filters::Tikhonov(2.0));
    const Eigen::VectorXd smoothed = lowpass(gsp::densematrix(noisy))[0].col(0);
    const Eigen::VectorXd tv = gsp::TotalVariation(graph.incidence())
                                   .setGamma(0.3)
                                   .setTolerance(1e-5)
                                   .setMaxIterations(50000)
                                   .apply(gsp::Signal<double>(noisy))
                                   .signal();
    std::cout << "RMSE  noisy " << rmse(noisy) << "  filter " << rmse(smoothed) << "  total variation " << rmse(tv) << "\n";

    // 2) reconstruction from every second node
    std::vector<Eigen::Index> nodes;
    for (Eigen::Index i = 0; i < n; i += 2) nodes.push_back(i);
    Eigen::VectorXd samples(static_cast<Eigen::Index>(nodes.size()));
    for (std::size_t k = 0; k < nodes.size(); ++k) samples(static_cast<Eigen::Index>(k)) = noisy(nodes[k]);

    const auto partial = gsp::Signal<double>::expand(samples, nodes, n);
    const Eigen::VectorXd full = gsp::Reconstructor(L).setGamma(0.5).apply(partial).signal();
    std::cout << "RMSE  reconstructed from " << nodes.size() << "/" << n << " nodes " << rmse(full) << "\n";

    // 3) Kron reduction onto the sampled nodes
    const gsp::sparsematrix reduced = gsp::KronReduction(L).apply(nodes);
    std::vector<Eigen::Triplet<double>> triplets;
    for (Eigen::Index i = 0; i < reduced.outerSize(); ++i)
        for (gsp::sparsematrix::InnerIterator it(reduced, i); it; ++it)
            if (it.row() != it.col() && it.value() < 0.0) triplets.emplace_back(it.row(), it.col(), -it.value());

    const auto k = static_cast<uint32_t>(nodes.size());
    gsp::sparsematrix weights(k, k);
    weights.setFromTriplets(triplets.begin(), triplets.end());

    gsp::SparseGraph small(k, false);
    small.setWeights(weights, false);
    for (uint32_t r = 0; r < k; ++r) small.setCoord(r, graph.coord(static_cast<uint32_t>(nodes[r])));
    std::cout << "Kron  " << n << " -> " << k << " nodes, " << triplets.size() / 2 << " edges\n";

    save(graph, noisy, "gsp_noisy.svg");
    save(graph, smoothed, "gsp_filtered.svg");
    save(graph, tv, "gsp_total_variation.svg");
    save(graph, full, "gsp_reconstructed.svg");
    save(small, samples, "gsp_kron.svg");
    return 0;
}
