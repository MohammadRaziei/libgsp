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
