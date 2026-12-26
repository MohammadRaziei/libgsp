#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/filters/GraphFilter.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/operators/GraphGradient.h"

namespace {

namespace gg = gsp::graphs;
namespace gf = gsp::filters;

}  // namespace

UTEST(Filters, LmaxBoundsTheLargestEigenvalue) {
    const auto graph = gg::Grid2d(8, 9).build();
    const Eigen::MatrixXd l(graph.laplacian());
    const double exact = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(l).eigenvalues().maxCoeff();
    const auto interval = gsp::spectral::estimateSpectrum(graph.laplacian());
    ASSERT_EQ(interval.lmin, 0.0);
    const double lmax = interval.lmax;
    ASSERT_GE(lmax, exact - 1e-9);
    ASSERT_LE(lmax, 1.05 * exact);
}

UTEST(Filters, DivOfGradIsTheLaplacian) {
    const auto graph = gg::Sensor(40).build<gsp::DenseGraph>();
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(40, 3);
    const gsp::GraphGradient gradient(graph.incidence());
    const Eigen::MatrixXd residual = gradient.adjoint(gradient.apply(x)) - graph.laplacian() * x;
    EXPECT_NEAR(residual.norm(), 0.0, 1e-9);
}

UTEST(Filters, ChebyshevMatchesTheEigendecomposition) {
    const auto graph = gg::Sensor(60).build();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es{Eigen::MatrixXd(graph.laplacian())};
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(60, 2);
    const gf::FilterBank h = gf::Heat(0.5);
    const Eigen::VectorXd response = es.eigenvalues().unaryExpr([&](double v) { return h[0](v, 0.0, 0.0); });
    const Eigen::MatrixXd expected = es.eigenvectors() * response.asDiagonal() * es.eigenvectors().transpose() * x;

    const gf::GraphFilter op(graph.laplacian(), h, 40);
    EXPECT_NEAR((op.analysis(x)[0] - expected).norm(), 0.0, 1e-6);

    const gf::GraphFilter given(graph.laplacian(), h, 40, es.eigenvalues().maxCoeff());
    EXPECT_NEAR((given.analysis(x)[0] - expected).norm(), 0.0, 1e-6);
}

UTEST(Filters, ChebyshevOnTheWeightMatrix) {
    const auto graph = gg::Sensor(60).build<gsp::DenseGraph>();
    const Eigen::MatrixXd w = graph.weights();
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(60, 2);
    const gf::GraphFilter op(w, {[](double l, double, double) { return l * l; }});
    ASSERT_LE(op.lmin(), Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(w).eigenvalues().minCoeff() + 1e-9);
    EXPECT_NEAR((op.analysis(x)[0] - w * (w * x)).norm(), 0.0, 1e-6);
}

UTEST(Filters, TightFramesSumToOne) {
    for (const auto& filter : {gf::Itersine(5).build(), gf::Meyer(5).build()}) {
        for (int s = 0; s <= 400; ++s) {
            const double lambda = 8.0 * s / 400;
            double sum = 0.0;
            for (std::size_t i = 0; i < filter.size(); ++i) sum += std::pow(filter[i](lambda, 8.0, 0.0), 2);
            EXPECT_NEAR(sum, 1.0, 1e-9);
        }
    }
}

UTEST(Filters, TightFramesStayNearlyTightWithChebyshev) {
    const auto graph = gg::Sensor(60).build();
    for (const auto& filter : {gf::Itersine(4).build(), gf::Meyer(4).build()}) {
        const gf::GraphFilter op(graph.laplacian(), filter, 80);
        const auto bounds = op.frameBounds();
        EXPECT_NEAR(bounds.lower, 1.0, 0.05);
        EXPECT_NEAR(bounds.upper, 1.0, 0.05);
    }
}

UTEST(Filters, GeneratorConvertsToABankAndSettersRecompute) {
    const auto graph = gg::Sensor(30).build();
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(30, 1);
    gf::GraphFilter filter(graph.laplacian(), gf::Meyer(3));
    ASSERT_EQ(filter.numKernels(), std::size_t(3));
    const double lmax = filter.lmax();
    filter.setOrder(50);
    const gf::GraphFilter fresh(graph.laplacian(), gf::Meyer(3).build(), 50, lmax);
    EXPECT_NEAR((filter(x)[2] - fresh(x)[2]).norm(), 0.0, 1e-9);
    ASSERT_EQ(gf::Meyer(3).response(Eigen::VectorXd::LinSpaced(10, 0.0, lmax), lmax).cols(), 3);
}
