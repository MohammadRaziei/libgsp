#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/reduction/GraphPyramid.h"

namespace {

Eigen::MatrixXd ringLaplacian(int n) {
    Eigen::MatrixXd l = 2.0 * Eigen::MatrixXd::Identity(n, n);
    for (int i = 0; i < n; ++i) l(i, (i + 1) % n) = l((i + 1) % n, i) = -1.0;
    return l;
}

}  // namespace

UTEST(GraphPyramid, SynthesisInvertsAnalysis) {
    gsp::GraphPyramid pyramid(ringLaplacian(128), 3);
    const gsp::densematrix x = gsp::densematrix::Random(128, 2);
    const auto c = pyramid.analysis(x);

    ASSERT_EQ(c.errors.size(), 3u);
    EXPECT_EQ(c.coarse.rows(), pyramid.laplacian(3).rows());
    EXPECT_NEAR((pyramid.synthesis(c) - x).norm(), 0.0, 1e-9);
}

UTEST(GraphPyramid, BipartiteRingKeepsEveryOtherNode) {
    gsp::GraphPyramid pyramid(ringLaplacian(64), 1);
    const auto& kept = pyramid.keptNodes(0);
    ASSERT_EQ(kept.size(), 32u);
    for (std::size_t i = 1; i < kept.size(); ++i) ASSERT_EQ(kept[i] - kept[i - 1], 2);
}

UTEST(GraphPyramid, PredictionSolvesTheRegularizedSystem) {
    // ring of 4, nodes 0 and 2 kept: x_1 = x_3 = (y_0 + y_2) / (2 + regularization)
    gsp::GraphPyramid pyramid(ringLaplacian(4), 1);
    pyramid.setRegularization(0.5);
    gsp::GraphPyramid::Coefficients c;
    c.coarse = Eigen::Vector2d(1.0, 4.0);
    c.errors = {gsp::densematrix::Zero(4, 1)};
    const gsp::densematrix x = pyramid.synthesis(c);
    EXPECT_NEAR(x(1, 0), 2.0, 1e-12);
    EXPECT_NEAR(x(3, 0), 2.0, 1e-12);
}

UTEST(GraphPyramid, RejectsBadInput) {
    EXPECT_EXCEPTION(gsp::GraphPyramid(ringLaplacian(8), 0), std::invalid_argument);
    gsp::GraphPyramid deep(ringLaplacian(8), 10);
    EXPECT_EXCEPTION(deep.analysis(gsp::densematrix::Zero(8, 1)), std::exception);
    gsp::GraphPyramid pyramid(ringLaplacian(8), 1);
    EXPECT_EXCEPTION(pyramid.analysis(gsp::densematrix::Zero(7, 1)), std::invalid_argument);
}

UTEST(GraphPyramid, SparseAndDenseInputsGiveTheSameResult) {
    const Eigen::MatrixXd dense = ringLaplacian(64);
    const Eigen::SparseMatrix<double> columns = dense.sparseView();
    const gsp::sparsematrix rows = dense.sparseView();
    const gsp::densematrix x = gsp::densematrix::Random(64, 1);

    const auto expected = gsp::GraphPyramid(dense, 2).analysis(x);
    for (const auto& c : {gsp::GraphPyramid(columns, 2).analysis(x), gsp::GraphPyramid(rows, 2).analysis(x)}) {
        EXPECT_NEAR((c.coarse - expected.coarse).norm(), 0.0, 1e-12);
        EXPECT_NEAR((c.errors[0] - expected.errors[0]).norm(), 0.0, 1e-12);
    }
}
