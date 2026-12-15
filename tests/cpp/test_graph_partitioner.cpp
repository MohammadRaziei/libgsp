// BisectionPartitioner: size bound, determinism, and the quality of the cut on graphs whose best cut is known.
#include <gtest/gtest.h>

#include <Eigen/Sparse>
#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "libgsp/spectral/detail/BisectionPartitioner.h"

class GraphPartitionerTest : public ::testing::Test {
protected:
    using Sp = gsp::sparsematrix;
    using Edges = std::vector<std::pair<int, int>>;
    using Partition = gsp::detail::GraphPartitioner::Partition;
    using Splitter = gsp::detail::BisectionPartitioner;

    static Sp adjacency(int n, const Edges& edges) {
        std::vector<Eigen::Triplet<double>> t;
        for (const auto& e : edges) {
            t.emplace_back(e.first, e.second, 1.0);
            t.emplace_back(e.second, e.first, 1.0);
        }
        Sp A(n, n);
        A.setFromTriplets(t.begin(), t.end());
        return A;
    }

    static Edges gridEdges(int rows, int cols, int offset = 0) {
        Edges E;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                if (c + 1 < cols) E.emplace_back(offset + r * cols + c, offset + r * cols + c + 1);
                if (r + 1 < rows) E.emplace_back(offset + r * cols + c, offset + (r + 1) * cols + c);
            }
        return E;
    }

    static Sp randomRegular(int n, int degree, unsigned seed) {
        std::mt19937 rng(seed);
        Edges E;
        std::vector<int> p(static_cast<size_t>(n));
        for (int k = 0; k < degree / 2; ++k) {
            std::iota(p.begin(), p.end(), 0);
            std::shuffle(p.begin(), p.end(), rng);
            for (int i = 0; i < n; ++i)
                if (i != p[static_cast<size_t>(i)]) E.emplace_back(i, p[static_cast<size_t>(i)]);
        }
        Sp A = adjacency(n, E);
        for (int k = 0; k < A.outerSize(); ++k)
            for (Sp::InnerIterator it(A, k); it; ++it) it.valueRef() = 1.0;  // duplicates were summed
        return A;
    }

    static void expectValid(const Sp& A, const Partition& p, int maxSize) {
        ASSERT_EQ(p.label.size(), static_cast<size_t>(A.rows()));
        std::vector<int> size(static_cast<size_t>(p.parts), 0);
        for (int l : p.label) {
            ASSERT_GE(l, 0);
            ASSERT_LT(l, p.parts);
            ++size[static_cast<size_t>(l)];
        }
        for (int s : size) {
            EXPECT_GE(s, 1);
            EXPECT_LE(s, maxSize);
        }
        EXPECT_LE(p.parts, 3 * static_cast<int>(A.rows()) / maxSize + 3);  // not shattered into tiny pieces
    }
};

TEST_F(GraphPartitionerTest, EveryVertexIsCoveredAndTheSizeBoundHolds) {
    const Sp grid = adjacency(576, gridEdges(24, 24));
    expectValid(grid, Splitter().partition(grid, 64), 64);
    Edges pathEdges;
    for (int i = 0; i + 1 < 1000; ++i) pathEdges.emplace_back(i, i + 1);
    const Sp path = adjacency(1000, pathEdges);
    expectValid(path, Splitter().partition(path, 50), 50);
    const Sp rr = randomRegular(700, 6, 3);
    expectValid(rr, Splitter().partition(rr, 40), 40);
    expectValid(rr, Splitter().partition(rr, 1), 1);
    expectValid(rr, Splitter().partition(rr, 5000), 5000);  // one cluster
    EXPECT_EQ(Splitter().partition(rr, 5000).parts, 1);
}

TEST_F(GraphPartitionerTest, TheResultDependsOnlyOnTheInputAndTheSeed) {
    const Sp A = randomRegular(500, 6, 11);
    const Partition a = Splitter(5).partition(A, 32), b = Splitter(5).partition(A, 32);
    EXPECT_EQ(a.label, b.label);
    expectValid(A, Splitter(6).partition(A, 32), 32);
}

TEST_F(GraphPartitionerTest, PlantedClustersAreRecovered) {
    // 8 blocks of 32 vertices (each vertex joined to the 3 nearest on both sides of its block ring), consecutive blocks
    // joined by 2 edges: the best cut into clusters of at most 32 vertices cuts exactly those 16 edges
    const int blocks = 8, size = 32;
    Edges E;
    for (int b = 0; b < blocks; ++b)
        for (int i = 0; i < size; ++i)
            for (int d = 1; d <= 3; ++d) E.emplace_back(b * size + i, b * size + (i + d) % size);
    for (int b = 0; b < blocks; ++b) {
        const int next = (b + 1) % blocks;
        E.emplace_back(b * size + 0, next * size + 5);
        E.emplace_back(b * size + 9, next * size + 20);
    }
    const Sp A = adjacency(blocks * size, E);
    const Partition p = Splitter().partition(A, size);
    expectValid(A, p, size);
    const double planted = 16.0 / static_cast<double>(E.size());
    EXPECT_LE(gsp::detail::GraphPartitioner::cutFraction(A, p), 1.5 * planted);
}

TEST_F(GraphPartitionerTest, AGridIsCutAlongStraightLines) {
    // 16 squares of 8 x 8 would cut 192 of 1984 edges (9.7%)
    const Sp A = adjacency(1024, gridEdges(32, 32));
    const Partition p = Splitter().partition(A, 64);
    expectValid(A, p, 64);
    EXPECT_LE(gsp::detail::GraphPartitioner::cutFraction(A, p), 0.14);
}

TEST_F(GraphPartitionerTest, APathIsCutAtFewPlaces) {
    Edges E;
    for (int i = 0; i + 1 < 1024; ++i) E.emplace_back(i, i + 1);
    const Sp A = adjacency(1024, E);
    const Partition p = Splitter().partition(A, 64);
    expectValid(A, p, 64);
    EXPECT_LE(gsp::detail::GraphPartitioner::cutFraction(A, p) * 1023.0, 2.0 * p.parts);  // at most 2 cut edges per cluster
}

TEST_F(GraphPartitionerTest, SeparateComponentsAreNotCut) {
    Edges E = gridEdges(10, 10, 0);
    const Edges second = gridEdges(10, 10, 100);
    E.insert(E.end(), second.begin(), second.end());
    const Sp A = adjacency(200, E);
    const Partition p = Splitter().partition(A, 100);
    expectValid(A, p, 100);
    EXPECT_EQ(gsp::detail::GraphPartitioner::cutFraction(A, p), 0.0);
}

TEST_F(GraphPartitionerTest, RejectsBadInput) {
    const Sp A = adjacency(10, {{0, 1}});
    EXPECT_THROW(Splitter().partition(A, 0), std::invalid_argument);
    Sp wide(3, 4);
    EXPECT_THROW(Splitter().partition(wide, 2), std::invalid_argument);
    EXPECT_EQ(Splitter().partition(Sp(0, 0), 4).parts, 0);
}

TEST_F(GraphPartitionerTest, ALargeGraphKeepsTheSizeBound) {
    const Sp A = randomRegular(20000, 6, 2);
    expectValid(A, Splitter().partition(A, 64), 64);
}
