#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/filters/ChebyshevOperator.h"
#include "libgsp/graphs/Generators.h"

namespace {

namespace gg = gsp::graphs;
namespace gf = gsp::filters;

}  // namespace

TEST(Filters, LmaxBoundsTheLargestEigenvalue) {
    const auto graph = gg::Grid2d(8, 9).build();
    const Eigen::MatrixXd l(graph.laplacian());
    const double exact = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(l).eigenvalues().maxCoeff();
    const auto interval = gsp::spectral::estimateSpectrum(graph.laplacian());
    ASSERT_EQ(interval.lmin, 0.0);
    const double lmax = interval.lmax;
    ASSERT_GE(lmax, exact - 1e-9);
    ASSERT_LE(lmax, 1.05 * exact);
}

TEST(Filters, DivOfGradIsTheLaplacian) {
    const auto graph = gg::Sensor(40).build<gsp::DenseGraph>();
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(40, 3);
    const Eigen::MatrixXd residual = graph.div(graph.grad(x)) - graph.laplacian() * x;
    EXPECT_NEAR(residual.norm(), 0.0, 1e-9);
}

TEST(Filters, ChebyshevMatchesTheEigendecomposition) {
    const auto graph = gg::Sensor(60).build();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es{Eigen::MatrixXd(graph.laplacian())};
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(60, 2);
    const auto h = gf::Heat(0.5).build();
    const Eigen::VectorXd response = es.eigenvalues().unaryExpr([&](double v) { return h.response(0, v, 0.0); });
    const Eigen::MatrixXd expected = es.eigenvectors() * response.asDiagonal() * es.eigenvectors().transpose() * x;

    const gf::ChebyshevOperator op(graph.laplacian(), h, 40);
    EXPECT_NEAR((op.analysis(x)[0] - expected).norm(), 0.0, 1e-6);

    const gf::ChebyshevOperator given(graph.laplacian(), h, 40, {0.0, es.eigenvalues().maxCoeff()});
    EXPECT_NEAR((given.analysis(x)[0] - expected).norm(), 0.0, 1e-6);
}

TEST(Filters, ChebyshevOnTheWeightMatrix) {
    const auto graph = gg::Sensor(60).build<gsp::DenseGraph>();
    const Eigen::MatrixXd w = graph.weights();
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(60, 2);
    const gf::ChebyshevOperator op(w, gf::Filter(gf::Kernel([](double l) { return l * l; })));
    ASSERT_LE(op.interval().lmin, Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(w).eigenvalues().minCoeff() + 1e-9);
    EXPECT_NEAR((op.analysis(x)[0] - w * (w * x)).norm(), 0.0, 1e-6);
}
