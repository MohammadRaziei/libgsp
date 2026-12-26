#include "conftest.hpp"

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
void expectPath(int* utest_result, const G& g) {
    ASSERT_EQ(g.degrees().size(), 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR_MSG(g.degrees()[i], kDegrees[i], ulps(kDegrees[i]), message("degree ", i).c_str());
        for (int j = 0; j < 3; ++j) EXPECT_NEAR_MSG(at(g.laplacian(), i, j), kLaplacian[i][j], ulps(kLaplacian[i][j]), message(i, ",", j).c_str());
    }
}

}  // namespace

template <class TypeParam>
static void GraphDerivedMatricesTest_ConstGraphGivesItsDerivedMatrices(int* utest_result) {
    const TypeParam g = makePath<TypeParam>();
    expectPath(utest_result, g);
    EXPECT_EQ(g.normalizedLaplacian().rows(), 3);
    EXPECT_EQ(g.normalizedWeight().rows(), 3);
    EXPECT_EQ(g.asymmetricNormalizedWeight().rows(), 3);
}
UTEST(GraphDerivedMatricesTest, ConstGraphGivesItsDerivedMatrices_SparseGraph) { GraphDerivedMatricesTest_ConstGraphGivesItsDerivedMatrices<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, ConstGraphGivesItsDerivedMatrices_DenseGraph) { GraphDerivedMatricesTest_ConstGraphGivesItsDerivedMatrices<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_DerivedMatricesAreRightAfterAMoveConstruction(int* utest_result) {
    TypeParam a = makePath<TypeParam>();
    expectPath(utest_result, a);
    TypeParam b(std::move(a));
    expectPath(utest_result, b);
}
UTEST(GraphDerivedMatricesTest, DerivedMatricesAreRightAfterAMoveConstruction_SparseGraph) { GraphDerivedMatricesTest_DerivedMatricesAreRightAfterAMoveConstruction<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, DerivedMatricesAreRightAfterAMoveConstruction_DenseGraph) { GraphDerivedMatricesTest_DerivedMatricesAreRightAfterAMoveConstruction<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_DerivedMatricesAreRightAfterAMoveAssignment(int* utest_result) {
    TypeParam b(3);
    b.setEdges({{0, 2, 7.0}}, false);
    EXPECT_NEAR(b.degrees()[0], 7.0, ulps(7.0));
    {
        TypeParam a = makePath<TypeParam>();
        expectPath(utest_result, a);
        b = std::move(a);
    }  // the graph b took the weights from is gone
    expectPath(utest_result, b);
}
UTEST(GraphDerivedMatricesTest, DerivedMatricesAreRightAfterAMoveAssignment_SparseGraph) { GraphDerivedMatricesTest_DerivedMatricesAreRightAfterAMoveAssignment<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, DerivedMatricesAreRightAfterAMoveAssignment_DenseGraph) { GraphDerivedMatricesTest_DerivedMatricesAreRightAfterAMoveAssignment<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_DerivedMatricesFollowTheEdgesWhenTheyAreSetAgain(int* utest_result) {
    TypeParam g = makePath<TypeParam>();
    expectPath(utest_result, g);
    g.setEdges({{0, 1, 1.0}}, false);
    EXPECT_NEAR(g.degrees()[0], 1.0, ulps(1.0));
    EXPECT_NEAR(g.degrees()[1], 1.0, ulps(1.0));
    EXPECT_NEAR(g.degrees()[2], 0.0, ulps(0.0));
}
UTEST(GraphDerivedMatricesTest, DerivedMatricesFollowTheEdgesWhenTheyAreSetAgain_SparseGraph) { GraphDerivedMatricesTest_DerivedMatricesFollowTheEdgesWhenTheyAreSetAgain<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, DerivedMatricesFollowTheEdgesWhenTheyAreSetAgain_DenseGraph) { GraphDerivedMatricesTest_DerivedMatricesFollowTheEdgesWhenTheyAreSetAgain<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_SeveralThreadsMayReadTheDerivedMatricesOfAConstGraph(int* utest_result) {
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
    for (int t = 0; t < 8; ++t) EXPECT_EQ_MSG(wrong[t], 0, message("thread ", t).c_str());
}
UTEST(GraphDerivedMatricesTest, SeveralThreadsMayReadTheDerivedMatricesOfAConstGraph_SparseGraph) { GraphDerivedMatricesTest_SeveralThreadsMayReadTheDerivedMatricesOfAConstGraph<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, SeveralThreadsMayReadTheDerivedMatricesOfAConstGraph_DenseGraph) { GraphDerivedMatricesTest_SeveralThreadsMayReadTheDerivedMatricesOfAConstGraph<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_AResultStaysValidWhenTheGraphChangesAfterwards(int* utest_result) {
    TypeParam g = makePath<TypeParam>();
    const auto laplacian = g.laplacian();
    const auto degrees = g.degrees();

    auto gen = g.iterEdges();
    auto e = gen.next();
    *e = 100.0;                               // write through an EdgeRef
    g.setEdges({{0, 2, 9.0}}, false);         // and replace every edge

    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(degrees[i], kDegrees[i], ulps(kDegrees[i]));
        for (int j = 0; j < 3; ++j) EXPECT_NEAR(at(laplacian, i, j), kLaplacian[i][j], ulps(kLaplacian[i][j]));
    }
    EXPECT_NEAR(g.degrees()[0], 9.0, ulps(9.0));
}
UTEST(GraphDerivedMatricesTest, AResultStaysValidWhenTheGraphChangesAfterwards_SparseGraph) { GraphDerivedMatricesTest_AResultStaysValidWhenTheGraphChangesAfterwards<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, AResultStaysValidWhenTheGraphChangesAfterwards_DenseGraph) { GraphDerivedMatricesTest_AResultStaysValidWhenTheGraphChangesAfterwards<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_DerivedMatricesSeeAnEdgeWrittenThroughAnEdgeRef(int* utest_result) {
    TypeParam g = makePath<TypeParam>();
    auto gen = g.iterEdges();
    auto e = gen.next();                      // edge (0, 1)
    *e = 10.0;
    EXPECT_NEAR(g.degrees()[0], 10.0, ulps(10.0));
    EXPECT_NEAR(g.degrees()[1], 12.5, ulps(12.5));
    EXPECT_NEAR(at(g.laplacian(), 0, 1), -10.0, ulps(-10.0));
    EXPECT_NEAR(at(g.laplacian(), 1, 0), -10.0, ulps(-10.0));
}
UTEST(GraphDerivedMatricesTest, DerivedMatricesSeeAnEdgeWrittenThroughAnEdgeRef_SparseGraph) { GraphDerivedMatricesTest_DerivedMatricesSeeAnEdgeWrittenThroughAnEdgeRef<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, DerivedMatricesSeeAnEdgeWrittenThroughAnEdgeRef_DenseGraph) { GraphDerivedMatricesTest_DerivedMatricesSeeAnEdgeWrittenThroughAnEdgeRef<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_NormalizedMatricesOfThePath(int* utest_result) {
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
        EXPECT_NEAR_MSG(row, 1.0, 1e-12, message("row ", i).c_str());
    }
}
UTEST(GraphDerivedMatricesTest, NormalizedMatricesOfThePath_SparseGraph) { GraphDerivedMatricesTest_NormalizedMatricesOfThePath<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, NormalizedMatricesOfThePath_DenseGraph) { GraphDerivedMatricesTest_NormalizedMatricesOfThePath<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_AnIsolatedNodeGivesZerosAndNoNaN(int* utest_result) {
    TypeParam g(3);
    g.setEdges({{0, 1, 2.0}}, false);          // node 2 has no edge
    for (const auto& m : {g.normalizedWeight(), g.normalizedLaplacian(), g.asymmetricNormalizedWeight()}) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_FALSE(std::isnan(at(m, 2, j)));
            EXPECT_FALSE(std::isnan(at(m, j, 2)));
        }
    }
    EXPECT_NEAR(g.degrees()[2], 0.0, ulps(0.0));
}
UTEST(GraphDerivedMatricesTest, AnIsolatedNodeGivesZerosAndNoNaN_SparseGraph) { GraphDerivedMatricesTest_AnIsolatedNodeGivesZerosAndNoNaN<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, AnIsolatedNodeGivesZerosAndNoNaN_DenseGraph) { GraphDerivedMatricesTest_AnIsolatedNodeGivesZerosAndNoNaN<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_ASelfLoopCountsInTheDegreeButNotInTheLaplacian(int* utest_result) {
    TypeParam g(2);
    g.setEdges({{0, 1, 1.0}, {1, 1, 3.0}}, false);
    EXPECT_NEAR(g.degrees()[1], 4.0, ulps(4.0));
    EXPECT_NEAR(at(g.laplacian(), 1, 1), 1.0, ulps(1.0));    // d - w_11 = 4 - 3
    EXPECT_NEAR(at(g.laplacian(), 0, 0), 1.0, ulps(1.0));
}
UTEST(GraphDerivedMatricesTest, ASelfLoopCountsInTheDegreeButNotInTheLaplacian_SparseGraph) { GraphDerivedMatricesTest_ASelfLoopCountsInTheDegreeButNotInTheLaplacian<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, ASelfLoopCountsInTheDegreeButNotInTheLaplacian_DenseGraph) { GraphDerivedMatricesTest_ASelfLoopCountsInTheDegreeButNotInTheLaplacian<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void GraphDerivedMatricesTest_DegreesOfADirectedGraphAreRowSums(int* utest_result) {
    TypeParam g(3, true);
    g.setEdges({{0, 1, 2.0}, {0, 2, 3.0}, {1, 2, 4.0}}, true);
    EXPECT_NEAR(g.degrees()[0], 5.0, ulps(5.0));
    EXPECT_NEAR(g.degrees()[1], 4.0, ulps(4.0));
    EXPECT_NEAR(g.degrees()[2], 0.0, ulps(0.0));
}
UTEST(GraphDerivedMatricesTest, DegreesOfADirectedGraphAreRowSums_SparseGraph) { GraphDerivedMatricesTest_DegreesOfADirectedGraphAreRowSums<gsp::SparseGraph>(utest_result); }
UTEST(GraphDerivedMatricesTest, DegreesOfADirectedGraphAreRowSums_DenseGraph) { GraphDerivedMatricesTest_DegreesOfADirectedGraphAreRowSums<gsp::DenseGraph>(utest_result); }

// The functions on their own, on a plain Eigen matrix.
UTEST(GraphMatrices, WorkOnAnyEigenMatrix) {
    Eigen::MatrixXd W(3, 3);
    W << 0, 1.5, 0, 1.5, 0, 2.5, 0, 2.5, 0;
    const Eigen::MatrixXd L = gsp::matrix::laplacian(W);
    EXPECT_NEAR(L(1, 1), 4.0, ulps(4.0));
    EXPECT_NEAR(L(1, 2), -2.5, ulps(-2.5));

    Eigen::SparseMatrix<double> S = W.sparseView();
    EXPECT_EQ(Eigen::MatrixXd(gsp::matrix::laplacian(S)), L);
    EXPECT_EQ(gsp::matrix::degrees(S), gsp::matrix::degrees(W));
}
