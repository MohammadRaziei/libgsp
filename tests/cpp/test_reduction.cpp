#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/reduction/KronReduction.h"

UTEST(KronReduction, PathBecomesOneEdgeInSeries) {
    Eigen::MatrixXd l(3, 3);
    l << 1, -1, 0, -1, 2, -1, 0, -1, 1;
    Eigen::MatrixXd expected(2, 2);
    expected << 0.5, -0.5, -0.5, 0.5;
    const Eigen::MatrixXd reduced(gsp::KronReduction(l).apply({0, 2}));
    EXPECT_NEAR((reduced - expected).norm(), 0.0, 1e-12);
}

UTEST(KronReduction, StarBecomesATriangle) {
    Eigen::MatrixXd l(4, 4);
    l << 3, -1, -1, -1, -1, 1, 0, 0, -1, 0, 1, 0, -1, 0, 0, 1;
    const Eigen::MatrixXd reduced(gsp::KronReduction(l).apply({1, 2, 3}));
    const Eigen::MatrixXd expected = Eigen::MatrixXd::Identity(3, 3) - Eigen::MatrixXd::Constant(3, 3, 1.0 / 3.0);
    EXPECT_NEAR((reduced - expected).norm(), 0.0, 1e-12);
}

UTEST(KronReduction, ComponentWithoutAKeptNodeThrows) {
    Eigen::MatrixXd l = Eigen::MatrixXd::Zero(4, 4);
    l.block(0, 0, 2, 2) << 1, -1, -1, 1;
    l.block(2, 2, 2, 2) << 1, -1, -1, 1;
    ASSERT_EXCEPTION(gsp::KronReduction(l).apply({0}), std::invalid_argument);
}

UTEST(KronReduction, ThresholdKeepsItALaplacian) {
    // edges 0-1 (weight 1), 0-2 (weight 0.001), no node eliminated
    Eigen::MatrixXd l(3, 3);
    l << 1.001, -1, -0.001, -1, 1, 0, -0.001, 0, 0.001;
    Eigen::MatrixXd expected(3, 3);
    expected << 1, -1, 0, -1, 1, 0, 0, 0, 0;
    const Eigen::MatrixXd reduced(gsp::KronReduction(l).setThreshold(0.01).apply({0, 1, 2}));
    EXPECT_NEAR((reduced - expected).norm(), 0.0, 1e-12);
}

UTEST(KronReduction, GraphHasTheReducedWeights) {
    Eigen::MatrixXd l(3, 3);
    l << 1, -1, 0, -1, 2, -1, 0, -1, 1;
    const auto graph = gsp::KronReduction(l).graph({0, 2});
    ASSERT_EQ(graph.numNodes(), 2u);
    EXPECT_NEAR(Eigen::MatrixXd(graph.weights())(0, 1), 0.5, 1e-12);
}
