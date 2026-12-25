#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/filters/Filters.h"
#include "libgsp/graphs/Generators.h"

namespace {

namespace gg = gsp::graphs;
namespace gf = gsp::filters;

}  // namespace

TEST(Filters, LmaxBoundsTheLargestEigenvalue) {
    const auto graph = gg::Grid2d(8, 9).build();
    const Eigen::MatrixXd l(graph.laplacian());
    const double exact = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(l).eigenvalues().maxCoeff();
    ASSERT_GE(graph.lmax(), exact - 1e-9);
    ASSERT_LE(graph.lmax(), 1.05 * exact);
}

TEST(Filters, DivOfGradIsTheLaplacian) {
    const auto graph = gg::Sensor(40).build<gsp::DenseGraph>();
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(40, 3);
    const Eigen::MatrixXd diff = graph.div(graph.grad(x)) - graph.laplacian() * x;
    ASSERT_NEAR(diff.norm(), 0.0, 1e-9);
}

TEST(Filters, ChebyshevMatchesTheEigendecomposition) {
    const auto graph = gg::Sensor(60).build();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es{Eigen::MatrixXd(graph.laplacian())};
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(60, 2);
    const auto h = gf::heat(0.5);
    const Eigen::VectorXd response = es.eigenvalues().unaryExpr([&](double v) { return h(v); });
    const Eigen::MatrixXd expected = es.eigenvectors() * response.asDiagonal() * es.eigenvectors().transpose() * x;

    const gf::ChebyshevFilter filter(graph, {h}, 40);
    ASSERT_NEAR((filter.analysis(x)[0] - expected).norm(), 0.0, 1e-6);
}
