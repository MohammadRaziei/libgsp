#include <gtest/gtest.h>

#include <cmath>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "libgsp/Graph.h"
#include "libgsp/utils/GraphMatrices.h"

// The matrices derived from the weights of a graph (degrees, laplacian, normalized weights) are computed when asked and
// returned by value. These tests pin down that they are right, that they stay right after the graph is moved or
// changed (a result never refers to the graph), and that a const graph can be asked from several threads.

namespace {

// 0 --1.5-- 1 --2.5-- 2, undirected: degrees (1.5, 4, 2.5), L = D - W
template <class G>
G makePath() {
    G g(3);
    g.setEdges({{0, 1, 1.5}, {1, 2, 2.5}}, false);
    return g;
}

const double kDegrees[3] = {1.5, 4.0, 2.5};
const double kLaplacian[3][3] = {{1.5, -1.5, 0.0}, {-1.5, 4.0, -2.5}, {0.0, -2.5, 2.5}};

template <class Mat>
double at(const Mat& m, int i, int j) {
    return m.coeff(i, j);
}

template <class G>
void expectPath(const G& g) {
    ASSERT_EQ(g.degrees().size(), 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(g.degrees()[i], kDegrees[i]) << "degree " << i;
        for (int j = 0; j < 3; ++j) EXPECT_DOUBLE_EQ(at(g.laplacian(), i, j), kLaplacian[i][j]) << i << "," << j;
    }
}

template <class G>
class GraphDerivedMatricesTest : public ::testing::Test {};
using GraphKinds = ::testing::Types<gsp::SparseGraph, gsp::DenseGraph>;
TYPED_TEST_SUITE(GraphDerivedMatricesTest, GraphKinds);

}  // namespace

TYPED_TEST(GraphDerivedMatricesTest, ConstGraphGivesItsDerivedMatrices) {
    const TypeParam g = makePath<TypeParam>();
    expectPath(g);
    EXPECT_EQ(g.normalizedLaplacian().rows(), 3);
    EXPECT_EQ(g.normalizedWeight().rows(), 3);
    EXPECT_EQ(g.asymmetricNormalizedWeight().rows(), 3);
}

TYPED_TEST(GraphDerivedMatricesTest, DerivedMatricesAreRightAfterAMoveConstruction) {
    TypeParam a = makePath<TypeParam>();
    expectPath(a);
    TypeParam b(std::move(a));
    expectPath(b);
}

TYPED_TEST(GraphDerivedMatricesTest, DerivedMatricesAreRightAfterAMoveAssignment) {
    TypeParam b(3);
    b.setEdges({{0, 2, 7.0}}, false);
    EXPECT_DOUBLE_EQ(b.degrees()[0], 7.0);
    {
        TypeParam a = makePath<TypeParam>();
        expectPath(a);
        b = std::move(a);
    }  // the graph b took the weights from is gone
    expectPath(b);
}

TYPED_TEST(GraphDerivedMatricesTest, DerivedMatricesFollowTheEdgesWhenTheyAreSetAgain) {
    TypeParam g = makePath<TypeParam>();
    expectPath(g);
    g.setEdges({{0, 1, 1.0}}, false);
    EXPECT_DOUBLE_EQ(g.degrees()[0], 1.0);
    EXPECT_DOUBLE_EQ(g.degrees()[1], 1.0);
    EXPECT_DOUBLE_EQ(g.degrees()[2], 0.0);
}

TYPED_TEST(GraphDerivedMatricesTest, SeveralThreadsMayReadTheDerivedMatricesOfAConstGraph) {
    const TypeParam g = makePath<TypeParam>();
    std::vector<std::thread> threads;
    std::vector<int> wrong(8, 0);
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&g, &wrong, t] {
            for (int k = 0; k < 200; ++k) {
                if (g.degrees()[1] != 4.0) ++wrong[t];
                if (g.laplacian().coeff(0, 1) != -1.5) ++wrong[t];
                if (g.normalizedLaplacian().rows() != 3) ++wrong[t];
            }
        });
    }
    for (auto& th : threads) th.join();
    for (int t = 0; t < 8; ++t) EXPECT_EQ(wrong[t], 0) << "thread " << t;
}

TYPED_TEST(GraphDerivedMatricesTest, AResultStaysValidWhenTheGraphChangesAfterwards) {
    TypeParam g = makePath<TypeParam>();
    const auto laplacian = g.laplacian();
    const auto degrees = g.degrees();

    auto gen = g.iterEdges();
    auto e = gen.next();
    *e = 100.0;                               // write through an EdgeRef
    g.setEdges({{0, 2, 9.0}}, false);         // and replace every edge

    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(degrees[i], kDegrees[i]);
        for (int j = 0; j < 3; ++j) EXPECT_DOUBLE_EQ(at(laplacian, i, j), kLaplacian[i][j]);
    }
    EXPECT_DOUBLE_EQ(g.degrees()[0], 9.0);
}

TYPED_TEST(GraphDerivedMatricesTest, DerivedMatricesSeeAnEdgeWrittenThroughAnEdgeRef) {
    TypeParam g = makePath<TypeParam>();
    auto gen = g.iterEdges();
    auto e = gen.next();                      // edge (0, 1)
    *e = 10.0;
    EXPECT_DOUBLE_EQ(g.degrees()[0], 10.0);
    EXPECT_DOUBLE_EQ(g.degrees()[1], 12.5);
    EXPECT_DOUBLE_EQ(at(g.laplacian(), 0, 1), -10.0);
    EXPECT_DOUBLE_EQ(at(g.laplacian(), 1, 0), -10.0);
}

TYPED_TEST(GraphDerivedMatricesTest, NormalizedMatricesOfThePath) {
    const TypeParam g = makePath<TypeParam>();
    const double s01 = 1.5 / std::sqrt(1.5 * 4.0), s12 = 2.5 / std::sqrt(4.0 * 2.5);

    const auto N = g.normalizedWeight();
    EXPECT_NEAR(at(N, 0, 1), s01, 1e-12);
    EXPECT_NEAR(at(N, 1, 0), s01, 1e-12);
    EXPECT_NEAR(at(N, 1, 2), s12, 1e-12);
    EXPECT_NEAR(at(N, 0, 2), 0.0, 1e-12);

    const auto NL = g.normalizedLaplacian();   // I - D^-1/2 W D^-1/2 when no node is isolated
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) EXPECT_NEAR(at(NL, i, j), (i == j ? 1.0 : 0.0) - at(N, i, j), 1e-12);

    const auto P = g.asymmetricNormalizedWeight();   // D^-1 W: each row sums to 1
    for (int i = 0; i < 3; ++i) {
        double row = 0.0;
        for (int j = 0; j < 3; ++j) row += at(P, i, j);
        EXPECT_NEAR(row, 1.0, 1e-12) << "row " << i;
    }
}

TYPED_TEST(GraphDerivedMatricesTest, AnIsolatedNodeGivesZerosAndNoNaN) {
    TypeParam g(3);
    g.setEdges({{0, 1, 2.0}}, false);          // node 2 has no edge
    for (const auto& m : {g.normalizedWeight(), g.normalizedLaplacian(), g.asymmetricNormalizedWeight()}) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_FALSE(std::isnan(at(m, 2, j)));
            EXPECT_FALSE(std::isnan(at(m, j, 2)));
        }
    }
    EXPECT_DOUBLE_EQ(g.degrees()[2], 0.0);
}

TYPED_TEST(GraphDerivedMatricesTest, ASelfLoopCountsInTheDegreeButNotInTheLaplacian) {
    TypeParam g(2);
    g.setEdges({{0, 1, 1.0}, {1, 1, 3.0}}, false);
    EXPECT_DOUBLE_EQ(g.degrees()[1], 4.0);
    EXPECT_DOUBLE_EQ(at(g.laplacian(), 1, 1), 1.0);    // d - w_11 = 4 - 3
    EXPECT_DOUBLE_EQ(at(g.laplacian(), 0, 0), 1.0);
}

TYPED_TEST(GraphDerivedMatricesTest, DegreesOfADirectedGraphAreRowSums) {
    TypeParam g(3, true);
    g.setEdges({{0, 1, 2.0}, {0, 2, 3.0}, {1, 2, 4.0}}, true);
    EXPECT_DOUBLE_EQ(g.degrees()[0], 5.0);
    EXPECT_DOUBLE_EQ(g.degrees()[1], 4.0);
    EXPECT_DOUBLE_EQ(g.degrees()[2], 0.0);
}

// The functions on their own, on a plain Eigen matrix.
TEST(GraphMatrices, WorkOnAnyEigenMatrix) {
    Eigen::MatrixXd W(3, 3);
    W << 0, 1.5, 0, 1.5, 0, 2.5, 0, 2.5, 0;
    const Eigen::MatrixXd L = gsp::matrix::laplacian(W);
    EXPECT_DOUBLE_EQ(L(1, 1), 4.0);
    EXPECT_DOUBLE_EQ(L(1, 2), -2.5);

    Eigen::SparseMatrix<double> S = W.sparseView();
    EXPECT_EQ(Eigen::MatrixXd(gsp::matrix::laplacian(S)), L);
    EXPECT_EQ(gsp::matrix::degrees(S), gsp::matrix::degrees(W));
}
