// tests/cpp/test_edge_write_through.cpp
//
// What writing through an EdgeRef must preserve in the graph it belongs to: the symmetry of an
// undirected graph, and the derived matrices (degrees, Laplacian), which are cached.

#include <gtest/gtest.h>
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

template <class G>
class WriteThroughTest : public ::testing::Test {};
using GraphTypes = ::testing::Types<gsp::SparseGraph, gsp::DenseGraph>;
TYPED_TEST_SUITE(WriteThroughTest, GraphTypes);

} // namespace

TYPED_TEST(WriteThroughTest, UndirectedWriteKeepsTheMatrixSymmetric) {
    auto g = makeGraph<TypeParam>(false);
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    const uint32_t i = e->source(), j = e->target();

    *e = 7.0;

    EXPECT_DOUBLE_EQ(at(g, i, j), 7.0);
    EXPECT_DOUBLE_EQ(at(g, j, i), 7.0);
}

TYPED_TEST(WriteThroughTest, DirectedWriteTouchesOnlyItsOwnEntry) {
    auto g = makeGraph<TypeParam>(true);
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    const uint32_t i = e->source(), j = e->target();
    const double reverse_before = at(g, j, i);

    *e = 7.0;

    EXPECT_DOUBLE_EQ(at(g, i, j), 7.0);
    EXPECT_DOUBLE_EQ(at(g, j, i), reverse_before);
}

TYPED_TEST(WriteThroughTest, WriteInvalidatesTheCachedDegrees) {
    auto g = makeGraph<TypeParam>(false);
    ASSERT_DOUBLE_EQ(g.degrees()(0), 2.0);   // fills the cache
    ASSERT_DOUBLE_EQ(g.degrees()(1), 5.0);

    auto gen = g.iterEdges();
    auto e = gen.next();                      // edge (0, 1)
    ASSERT_TRUE(e.has_value());
    *e = 10.0;

    EXPECT_DOUBLE_EQ(g.degrees()(0), 10.0);
    EXPECT_DOUBLE_EQ(g.degrees()(1), 13.0);
    EXPECT_DOUBLE_EQ(g.degrees()(2), 3.0);
}

TYPED_TEST(WriteThroughTest, WriteInvalidatesTheCachedLaplacian) {
    auto g = makeGraph<TypeParam>(false);
    ASSERT_DOUBLE_EQ(Eigen::MatrixXd(g.laplacian())(0, 0), 2.0);   // fills the cache

    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    *e = 10.0;

    const Eigen::MatrixXd L = g.laplacian();
    EXPECT_DOUBLE_EQ(L(0, 0), 10.0);
    EXPECT_DOUBLE_EQ(L(0, 1), -10.0);
    EXPECT_DOUBLE_EQ(L(1, 0), -10.0);
}

TYPED_TEST(WriteThroughTest, SeveralWritesAfterTheCacheWasFilledAreAllSeen) {
    auto g = makeGraph<TypeParam>(false);
    (void)g.degrees();
    auto gen = g.iterEdges();
    while (auto e = gen.next()) {
        (void)g.degrees();   // the cache is rebuilt between writes
        *e = e->weight() * 2.0;
    }
    EXPECT_DOUBLE_EQ(g.degrees()(0), 4.0);
    EXPECT_DOUBLE_EQ(g.degrees()(1), 10.0);
    EXPECT_DOUBLE_EQ(g.degrees()(2), 6.0);
}
