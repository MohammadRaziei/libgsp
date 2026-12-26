#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/EdgeGraph.h"
#include "libgsp/Graph.h"

namespace {

Eigen::MatrixXd dense(const gsp::DenseGraph& g) { return g.weights(); }

gsp::DenseGraph pair(double first, double second) {
    Eigen::MatrixXd w = Eigen::MatrixXd::Zero(3, 3);
    w(0, 1) = w(1, 0) = first;
    w(1, 2) = w(2, 1) = second;
    gsp::DenseGraph g(3);
    g.setWeights(w, false);
    return g;
}

}  // namespace

UTEST(GraphAlgebra, Identities) {
    const auto a = pair(3.0, -1.0);
    const auto b = pair(5.0, 0.0);
    EXPECT_NEAR((dense((a | b) + (a & b)) - dense(a + b)).norm(), 0.0, 1e-12);
    EXPECT_NEAR((dense((a | b) - (a & b)) - dense(abs(a - b))).norm(), 0.0, 1e-12);
    EXPECT_NEAR((dense(2.0 * a) - dense(a + a)).norm(), 0.0, 1e-12);
    EXPECT_NEAR((dense(-a / 2.0) + 0.5 * dense(a)).norm(), 0.0, 1e-12);
    EXPECT_NEAR(dense(a - a).norm(), 0.0, 1e-12);
    ASSERT_FALSE((a + b).isDirected());
}

UTEST(GraphAlgebra, MixedTypesThroughTheBase) {
    auto a = pair(1.0, 2.0);
    const auto b = pair(4.0, 0.0).toSparse();
    gsp::BaseGraph& base = a;
    base.imaximum(b);
    EXPECT_NEAR((dense(a) - dense(pair(4.0, 2.0))).norm(), 0.0, 1e-12);
}

UTEST(GraphAlgebra, SetDirectedRejectsAsymmetricWeights) {
    Eigen::MatrixXd w = Eigen::MatrixXd::Zero(2, 2);
    w(0, 1) = 1.0;
    gsp::DenseGraph g(2);
    g.setWeights(w);
    ASSERT_EXCEPTION(g.setDirected(false), std::invalid_argument);
}

UTEST(GraphAlgebra, EdgeGraph) {
    gsp::EdgeGraph a(3);
    a.setEdges({{0, 1, 3.0}, {1, 2, -1.0}}, false);
    gsp::EdgeGraph b(3);
    b.setEdges({{0, 1, 5.0}}, false);

    const auto sum = a + b;
    ASSERT_EQ(sum.numEdges(), std::size_t(2));
    EXPECT_NEAR((dense(sum.toDense()) - dense(pair(8.0, -1.0))).norm(), 0.0, 1e-12);
    EXPECT_NEAR((dense((a & b).toDense()) - dense(pair(3.0, -1.0))).norm(), 0.0, 1e-12);
    ASSERT_EQ((a - a).numEdges(), std::size_t(0));
    EXPECT_NEAR((dense((2.0 * abs(a)).toDense()) - dense(pair(6.0, 2.0))).norm(), 0.0, 1e-12);
}

UTEST(GraphAlgebra, EdgeGraphBecomesDirected) {
    gsp::EdgeGraph a(3);
    Eigen::MatrixXd w = Eigen::MatrixXd::Zero(3, 3);
    w(0, 1) = 1.0;
    w(2, 2) = 4.0;
    gsp::DenseGraph directed(3);
    directed.setWeights(w);
    a.iadd(directed);
    ASSERT_TRUE(a.isDirected());
    EXPECT_NEAR((dense(a.toDense()) - w).norm(), 0.0, 1e-12);
}
