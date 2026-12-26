#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/filters/GraphFilter.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/reconstruction/Reconstructor.h"
#include "libgsp/reconstruction/TotalVariation.h"

namespace {

namespace gg = gsp::graphs;
namespace gf = gsp::filters;

}  // namespace

UTEST(Reconstruction, CompactAndExpand) {
    const auto s = gsp::Signal<double>::expand(Eigen::Vector2d(3.0, 4.0), {1, 3}, 5);
    ASSERT_EQ(s.compact().size(), 2);
    EXPECT_NEAR((s.compact() - Eigen::Vector2d(3.0, 4.0)).norm(), 0.0, 1e-12);
    ASSERT_FALSE(s.mask(0));
    ASSERT_TRUE(s.mask(3));
}

UTEST(Reconstruction, InterpolationKeepsTheSamples) {
    const auto graph = gg::Grid2d(6, 7).build();
    const std::vector<Eigen::Index> nodes{0, 6, 20, 35, 41};
    const Eigen::VectorXd values = Eigen::VectorXd::Random(5);
    const auto full = gsp::Reconstructor(graph.laplacian()).apply(gsp::Signal<double>::expand(values, nodes, 42));
    const Eigen::VectorXd residual = graph.laplacian() * Eigen::VectorXd(full.signal());
    for (Eigen::Index i = 0; i < 42; ++i) {
        const auto k = std::find(nodes.begin(), nodes.end(), i) - nodes.begin();
        if (k < 5)
            EXPECT_NEAR(full.signal()(i), values(k), 1e-12);
        else
            EXPECT_NEAR(residual(i), 0.0, 1e-6);
    }
}

UTEST(Reconstruction, RegularizedMatchesTheDenseSolve) {
    const auto graph = gg::Grid2d(5, 5).build();
    const std::vector<Eigen::Index> nodes{0, 7, 12, 24};
    const auto s = gsp::Signal<double>::expand(Eigen::Vector4d(1, -2, 3, 0.5), nodes, 25);
    Eigen::MatrixXd a = 0.3 * Eigen::MatrixXd(graph.laplacian());
    for (const auto i : nodes) a(i, i) += 1.0;
    const Eigen::VectorXd expected = a.ldlt().solve(Eigen::VectorXd(s.signal()));
    const auto full = gsp::Reconstructor(graph.laplacian()).setGamma(0.3).apply(s);
    EXPECT_NEAR((Eigen::VectorXd(full.signal()) - expected).norm(), 0.0, 1e-5);
}

UTEST(Reconstruction, ComponentWithoutSampleThrows) {
    Eigen::MatrixXd l = Eigen::MatrixXd::Zero(4, 4);
    l.block(0, 0, 2, 2) << 1, -1, -1, 1;
    l.block(2, 2, 2, 2) << 1, -1, -1, 1;
    const auto s = gsp::Signal<double>::expand(Eigen::VectorXd::Ones(1), {0}, 4);
    ASSERT_EXCEPTION(gsp::Reconstructor(l).apply(s), std::invalid_argument);
}

UTEST(Reconstruction, FilterBankInverse) {
    const auto graph = gg::Sensor(50).build();
    const gf::FilterBank bank{[](double l, double, double) { return std::exp(-l); },
                              [](double l, double lmax, double) { return l / lmax; }};
    const gf::GraphFilter op(graph.laplacian(), bank);
    ASSERT_GT(op.frameBounds().lower, 0.0);
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(50, 2);
    EXPECT_NEAR((op.inverse(op.analysis(x)) - x).norm(), 0.0, 1e-5);
}

UTEST(TotalVariation, DenoisingOneEdge) {
    // min 1/2 (a^2 + (b - 2)^2) + 0.5 |a - b|  ->  (0.5, 1.5)
    gsp::sparsematrix b(2, 1);
    b.insert(0, 0) = -1.0;
    b.insert(1, 0) = 1.0;
    const auto s = gsp::Signal<double>::expand(Eigen::Vector2d(0.0, 2.0), {0, 1}, 2);
    const auto x = gsp::TotalVariation(b).setGamma(0.5).apply(s);
    EXPECT_NEAR(x.signal()(0), 0.5, 1e-4);
    EXPECT_NEAR(x.signal()(1), 1.5, 1e-4);
}

UTEST(TotalVariation, InpaintingTakesTheMedian) {
    // a star whose center is missing: sum |c - leaf| is minimal at the median of the leaves
    gsp::sparsematrix b(4, 3);
    for (int e = 0; e < 3; ++e) {
        b.insert(0, e) = -1.0;
        b.insert(e + 1, e) = 1.0;
    }
    const auto s = gsp::Signal<double>::expand(Eigen::Vector3d(0.0, 0.0, 3.0), {1, 2, 3}, 4);
    const auto x = gsp::TotalVariation(b).apply(s);
    EXPECT_NEAR(x.signal()(0), 0.0, 1e-4);
    EXPECT_NEAR(x.signal()(3), 3.0, 1e-12);
}
