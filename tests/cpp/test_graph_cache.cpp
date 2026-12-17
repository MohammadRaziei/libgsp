#include <gtest/gtest.h>

#include <thread>
#include <vector>

#include "libgsp/Graph.h"

// The derived matrices of a graph (degrees, laplacian, normalized weights) are cached. These tests pin down that
// the cache belongs to the graph it was computed for: it is rebuilt after a move (the cache keeps a pointer to the
// weights of the graph, which a move empties), and that it can be asked of a const graph, from several threads.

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
class GraphCacheTest : public ::testing::Test {};
using GraphKinds = ::testing::Types<gsp::SparseGraph, gsp::DenseGraph>;
TYPED_TEST_SUITE(GraphCacheTest, GraphKinds);

}  // namespace

TYPED_TEST(GraphCacheTest, ConstGraphGivesItsDerivedMatrices) {
    const TypeParam g = makePath<TypeParam>();
    expectPath(g);
    EXPECT_EQ(&g.laplacian(), &g.laplacian());  // computed once
    EXPECT_EQ(g.normalizedLaplacian().rows(), 3);
    EXPECT_EQ(g.normalizedWeight().rows(), 3);
    EXPECT_EQ(g.asymmetricNormalizedWeight().rows(), 3);
}

TYPED_TEST(GraphCacheTest, CacheComputedBeforeAMoveConstructionIsStillRight) {
    TypeParam a = makePath<TypeParam>();
    expectPath(a);  // fills the cache
    TypeParam b(std::move(a));
    expectPath(b);
}

TYPED_TEST(GraphCacheTest, CacheComputedBeforeAMoveAssignmentIsStillRight) {
    TypeParam b(3);
    b.setEdges({{0, 2, 7.0}}, false);
    EXPECT_DOUBLE_EQ(b.degrees()[0], 7.0);  // b has a cache of its own, of other weights
    {
        TypeParam a = makePath<TypeParam>();
        expectPath(a);
        b = std::move(a);
    }  // the graph b took the weights from is gone: its cache must not be what b reads
    expectPath(b);
}

TYPED_TEST(GraphCacheTest, SettingEdgesAfterTheCacheWasFilledRebuildsIt) {
    TypeParam g = makePath<TypeParam>();
    expectPath(g);
    g.setEdges({{0, 1, 1.0}}, false);
    EXPECT_DOUBLE_EQ(g.degrees()[0], 1.0);
    EXPECT_DOUBLE_EQ(g.degrees()[1], 1.0);
    EXPECT_DOUBLE_EQ(g.degrees()[2], 0.0);
}

TYPED_TEST(GraphCacheTest, SeveralThreadsMayReadTheDerivedMatricesOfAConstGraph) {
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
