// tests/cpp/test_edge_write_through.cpp
//
// What writing through an EdgeRef must preserve in the graph it belongs to: the symmetry of an
// undirected graph, and the derived matrices (degrees, Laplacian), which are cached.

#include "conftest.hpp"
#include <Eigen/Dense>

#include "libgsp/Graph.h"

namespace {

template <class G>
G makeGraph(bool directed) {
    G g(3, directed);
    g.setEdges({gsp::Edge(0, 1, 2.0), gsp::Edge(1, 2, 3.0)}, directed);
    return g;
}

template <class G>
double at(const G& g, uint32_t i, uint32_t j) { return Eigen::MatrixXd(g.weights())(i, j); }

} // namespace

template <class TypeParam>
static void WriteThroughTest_UndirectedWriteKeepsTheMatrixSymmetric(int* utest_result) {
    auto g = makeGraph<TypeParam>(false);
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    const uint32_t i = e->source(), j = e->target();

    *e = 7.0;

    EXPECT_NEAR(at(g, i, j), 7.0, ulps(7.0));
    EXPECT_NEAR(at(g, j, i), 7.0, ulps(7.0));
}
UTEST(WriteThroughTest, UndirectedWriteKeepsTheMatrixSymmetric_SparseGraph) { WriteThroughTest_UndirectedWriteKeepsTheMatrixSymmetric<gsp::SparseGraph>(utest_result); }
UTEST(WriteThroughTest, UndirectedWriteKeepsTheMatrixSymmetric_DenseGraph) { WriteThroughTest_UndirectedWriteKeepsTheMatrixSymmetric<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void WriteThroughTest_DirectedWriteTouchesOnlyItsOwnEntry(int* utest_result) {
    auto g = makeGraph<TypeParam>(true);
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    const uint32_t i = e->source(), j = e->target();
    const double reverse_before = at(g, j, i);

    *e = 7.0;

    EXPECT_NEAR(at(g, i, j), 7.0, ulps(7.0));
    EXPECT_NEAR(at(g, j, i), reverse_before, ulps(reverse_before));
}
UTEST(WriteThroughTest, DirectedWriteTouchesOnlyItsOwnEntry_SparseGraph) { WriteThroughTest_DirectedWriteTouchesOnlyItsOwnEntry<gsp::SparseGraph>(utest_result); }
UTEST(WriteThroughTest, DirectedWriteTouchesOnlyItsOwnEntry_DenseGraph) { WriteThroughTest_DirectedWriteTouchesOnlyItsOwnEntry<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void WriteThroughTest_WriteInvalidatesTheCachedDegrees(int* utest_result) {
    auto g = makeGraph<TypeParam>(false);
    ASSERT_NEAR(g.degrees()(0), 2.0, ulps(2.0));   // fills the cache
    ASSERT_NEAR(g.degrees()(1), 5.0, ulps(5.0));

    auto gen = g.iterEdges();
    auto e = gen.next();                      // edge (0, 1)
    ASSERT_TRUE(e.has_value());
    *e = 10.0;

    EXPECT_NEAR(g.degrees()(0), 10.0, ulps(10.0));
    EXPECT_NEAR(g.degrees()(1), 13.0, ulps(13.0));
    EXPECT_NEAR(g.degrees()(2), 3.0, ulps(3.0));
}
UTEST(WriteThroughTest, WriteInvalidatesTheCachedDegrees_SparseGraph) { WriteThroughTest_WriteInvalidatesTheCachedDegrees<gsp::SparseGraph>(utest_result); }
UTEST(WriteThroughTest, WriteInvalidatesTheCachedDegrees_DenseGraph) { WriteThroughTest_WriteInvalidatesTheCachedDegrees<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void WriteThroughTest_WriteInvalidatesTheCachedLaplacian(int* utest_result) {
    auto g = makeGraph<TypeParam>(false);
    ASSERT_NEAR(Eigen::MatrixXd(g.laplacian())(0, 0), 2.0, ulps(2.0));   // fills the cache

    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    *e = 10.0;

    const Eigen::MatrixXd L = g.laplacian();
    EXPECT_NEAR(L(0, 0), 10.0, ulps(10.0));
    EXPECT_NEAR(L(0, 1), -10.0, ulps(-10.0));
    EXPECT_NEAR(L(1, 0), -10.0, ulps(-10.0));
}
UTEST(WriteThroughTest, WriteInvalidatesTheCachedLaplacian_SparseGraph) { WriteThroughTest_WriteInvalidatesTheCachedLaplacian<gsp::SparseGraph>(utest_result); }
UTEST(WriteThroughTest, WriteInvalidatesTheCachedLaplacian_DenseGraph) { WriteThroughTest_WriteInvalidatesTheCachedLaplacian<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void WriteThroughTest_SeveralWritesAfterTheCacheWasFilledAreAllSeen(int* utest_result) {
    auto g = makeGraph<TypeParam>(false);
    (void)g.degrees();
    auto gen = g.iterEdges();
    while (auto e = gen.next()) {
        (void)g.degrees();   // the cache is rebuilt between writes
        *e = e->weight() * 2.0;
    }
    EXPECT_NEAR(g.degrees()(0), 4.0, ulps(4.0));
    EXPECT_NEAR(g.degrees()(1), 10.0, ulps(10.0));
    EXPECT_NEAR(g.degrees()(2), 6.0, ulps(6.0));
}
UTEST(WriteThroughTest, SeveralWritesAfterTheCacheWasFilledAreAllSeen_SparseGraph) { WriteThroughTest_SeveralWritesAfterTheCacheWasFilledAreAllSeen<gsp::SparseGraph>(utest_result); }
UTEST(WriteThroughTest, SeveralWritesAfterTheCacheWasFilledAreAllSeen_DenseGraph) { WriteThroughTest_SeveralWritesAfterTheCacheWasFilledAreAllSeen<gsp::DenseGraph>(utest_result); }
