// The small GSPBox ports: filter designs, Comet, Spiral, LineGraph, modulate, localize, laplacian eigenmaps.
// Filter values are GSPBox's (Octave) at lmax = 4, lambda = 0, 0.5, ... 4.
#include <cmath>
#include <vector>

#include "conftest.hpp"
#include "libgsp/GraphOps.h"
#include "libgsp/algorithms/Paths.h"
#include "libgsp/filters/Filters.h"
#include "libgsp/filters/GraphFilter.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/operators/VertexFrequency.h"
#include "libgsp/spectral/DenseGraphFourier.h"
#include "libgsp/spectral/LaplacianEigenmaps.h"

namespace gf = gsp::filters;

UTEST(GspboxBasics, FilterDesignsMatchGspbox) {
    const Eigen::VectorXd lambdas = Eigen::VectorXd::LinSpaced(9, 0.0, 4.0);
    const std::vector<gf::FilterBank> banks{gf::HalfCosine(5), gf::Expwin(0.6, 1.0), gf::Simoncelli(), gf::Papadakis()};
    const std::vector<std::vector<double>> expected{
        {0.75000000000000022, 0.3705904774487398, 0.066987298107780757, 0, 0, 0, 0, 0, 0},
        {0.75, 0.9829629131445341, 0.93301270189221941, 0.62940952255126059, 0.25000000000000033, 0.017037086855465955, 0, 0, 0},
        {0, 0.14644660940672627, 0.5, 0.85355339059327373, 1, 0.85355339059327373, 0.5, 0.14644660940672627, 0},
        {0, 0, 0, 0.017037086855465899, 0.25000000000000011, 0.62940952255126048, 0.93301270189221941, 0.9829629131445341, 0.74999999999999989},
        {0, 0, 0, 0, 0, 0, 0.066987298107780757, 0.3705904774487398, 0.75000000000000022},
        {1, 0.97171805568530856, 0.66501287112251473, 0.256037508675242, 0.0081625711531598793, 0, 0, 0, 0},
        {1, 1, 1, 0.96458849797787083, 0.60672917513661706, 0.14573504619526023, 0, 0, 0},
        {0, 0, 0, 0.26375941607608072, 0.79490861615536679, 0.98932365599457162, 1, 1, 1},
        {1, 1, 1, 1, 0.70710678118654757, 0, 0, 0, 0},
        {0, 0, 0, 0, 0.70710678118654746, 1, 1, 1, 1},
    };
    std::size_t row = 0;
    for (const auto& bank : banks)
        for (const auto& kernel : bank) {
            ASSERT_LT(row, expected.size());
            for (Eigen::Index i = 0; i < lambdas.size(); ++i) EXPECT_NEAR(kernel(lambdas(i), 4.0, 0.0), expected[row][i], 1e-12);
            ++row;
        }
    EXPECT_EQ(row, expected.size());
    EXPECT_EXCEPTION(gf::HalfCosine(2), std::invalid_argument);
    EXPECT_EXCEPTION(gf::Expwin(0.0), std::invalid_argument);
}

UTEST(GspboxBasics, Graphs) {
    const auto comet = gsp::graphs::Comet(8, 3).build();
    EXPECT_EQ(comet.edges().size(), 7u);
    EXPECT_NEAR(comet.coords()(7, 0), 5.0, 1e-12);

    EXPECT_EQ(gsp::lineGraph(gsp::graphs::Comet(3, 2).build()).edges().size(), 1u);  // a path of two edges
    const auto line = gsp::lineGraph(gsp::graphs::Complete(4).build());                // the octahedron
    EXPECT_EQ(line.numNodes(), 6u);
    EXPECT_EQ(line.edges().size(), 12u);

    const auto spiral = gsp::graphs::Spiral(60).setSeed(1).build();
    EXPECT_GT(spiral.edges().size(), 30u);
    for (const auto& e : spiral.edges()) EXPECT_LT(std::abs(static_cast<int>(e.source()) - static_cast<int>(e.target())), 4);
}

UTEST(GspboxBasics, ModulateLocalizeEigenmaps) {
    const auto g = gsp::graphs::Path(6).build();
    auto transform = gsp::DenseGraphFourier::fromGraph(g);
    const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(6, 1);
    // the constant eigenvector is 1 / sqrt(n), up to its sign
    EXPECT_NEAR(gsp::modulate(transform, ones, 0).cwiseAbs().maxCoeff(), 1.0, 1e-10);
    EXPECT_NEAR(gsp::modulate(transform, ones, 3).norm(), std::sqrt(6.0), 1e-10);
    EXPECT_EXCEPTION((void)gsp::modulate(transform, ones, 6), std::invalid_argument);

    const gf::GraphFilter filter(g.laplacian(), gf::Heat(0.5));
    const auto atoms = gsp::localize(filter, {2, 4});
    Eigen::VectorXd delta = Eigen::VectorXd::Zero(6);
    delta(4) = 1.0;
    EXPECT_NEAR((atoms.at(0).col(1).cast<double>() - filter.apply(delta).cast<double>()).norm(), 0.0, 1e-10);
    EXPECT_EXCEPTION((void)gsp::localize(filter, {6}), std::invalid_argument);

    const Eigen::MatrixXd V = gsp::laplacianEigenmaps(g, 2);
    const Eigen::MatrixXd L = Eigen::MatrixXd(g.laplacian());
    const Eigen::VectorXd d = L.diagonal();
    for (int c = 0; c < 2; ++c) {
        const Eigen::VectorXd v = V.col(c);
        const double lambda = v.dot(L * v) / v.dot(d.cwiseProduct(v));
        EXPECT_GT(lambda, 1e-8);
        EXPECT_NEAR((L * v - lambda * d.cwiseProduct(v)).norm(), 0.0, 1e-10);
    }
}

UTEST(GspboxBasics, IranIsConnectedAndInPlace) {
    for (const bool art : {false, true}) {
        const auto g = gsp::graphs::Iran(150).setStringArt(art).build();
        EXPECT_EQ(g.numNodes(), 150u);
        EXPECT_GT(g.edges().size(), 150u);  // more than the outline
        for (const double distance : gsp::algorithms::bfs(g, 0).distance) EXPECT_LT(distance, 150.0);
        EXPECT_GT(g.coords().col(1).minCoeff(), 24.9);
        EXPECT_LT(g.coords().col(1).maxCoeff(), 39.9);
    }
    EXPECT_EXCEPTION(gsp::graphs::Iran(10), std::invalid_argument);
}
