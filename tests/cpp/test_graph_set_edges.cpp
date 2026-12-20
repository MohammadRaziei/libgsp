// tests/cpp/test_graph_set_edges.cpp
//
// Graph::setEdges (vector and generator overloads) on sparse and dense graphs: semantics, errors,
// the strong exception guarantee, and linear cost.

#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <chrono>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "libgsp/Graph.h"

namespace {

using Dense = Eigen::MatrixXd;

template <class G>
Dense weightsOf(const G& g) { return Dense(g.weights()); }

// n nodes, e random distinct undirected edges with weights in [0.5, 2], as a vector of Edge and as
// the dense matrix they describe.
struct RandomEdges {
    std::vector<gsp::Edge> edges;
    Dense matrix;
    RandomEdges(uint32_t n, size_t e, unsigned seed) : matrix(Dense::Zero(n, n)) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<uint32_t> pick(0, n - 1);
        std::uniform_real_distribution<double> w(0.5, 2.0);
        std::set<std::pair<uint32_t, uint32_t>> seen;
        while (edges.size() < e) {
            uint32_t i = pick(rng), j = pick(rng);
            if (i == j) continue;
            if (i > j) std::swap(i, j);
            if (!seen.insert({i, j}).second) continue;
            const double weight = w(rng);
            edges.emplace_back(i, j, weight);
            matrix(i, j) = matrix(j, i) = weight;
        }
    }
};

template <class G>
class SetEdges : public ::testing::Test {};
using GraphTypes = ::testing::Types<gsp::SparseGraph, gsp::DenseGraph>;
TYPED_TEST_SUITE(SetEdges, GraphTypes);

} // namespace

TYPED_TEST(SetEdges, UndirectedEdgesAreMirrored) {
    const RandomEdges r(60, 200, 1);
    TypeParam g(60, false);
    g.setEdges(r.edges, false);

    EXPECT_FALSE(g.isDirected());
    EXPECT_EQ(weightsOf(g), r.matrix);
}

TYPED_TEST(SetEdges, DirectedEdgesAreNotMirroredAndTheLastOneWins) {
    TypeParam g(4, true);
    g.setEdges({gsp::Edge(0, 1, 2.0), gsp::Edge(1, 2, 3.0), gsp::Edge(0, 1, 5.0)}, true);

    Dense expected = Dense::Zero(4, 4);
    expected(0, 1) = 5.0;   // overwritten by the later edge
    expected(1, 2) = 3.0;
    EXPECT_TRUE(g.isDirected());
    EXPECT_EQ(weightsOf(g), expected);
}

TYPED_TEST(SetEdges, ZeroWeightEdgesAndSelfLoopsAndMirroredDuplicates) {
    TypeParam g(4, false);
    // (1,0) repeats (0,1) with the same weight: allowed. (2,3) has weight 0: skipped. (3,3): self-loop.
    g.setEdges({gsp::Edge(0, 1, 2.0), gsp::Edge(1, 0, 2.0), gsp::Edge(2, 3, 0.0), gsp::Edge(3, 3, 4.0)}, false);

    Dense expected = Dense::Zero(4, 4);
    expected(0, 1) = expected(1, 0) = 2.0;
    expected(3, 3) = 4.0;
    EXPECT_EQ(weightsOf(g), expected);
}

TYPED_TEST(SetEdges, UndirectedEdgeGivenTwiceWithDifferentWeightsThrows) {
    TypeParam g(3, false);
    EXPECT_THROW(g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(1, 0, 2.0)}, false), std::invalid_argument);
    EXPECT_THROW(g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(0, 1, 2.0)}, false), std::invalid_argument);
}

TYPED_TEST(SetEdges, EndpointsMustBeNodes) {
    TypeParam g(3, false);
    EXPECT_THROW(g.setEdges({gsp::Edge(0, 3, 1.0)}, false), std::invalid_argument);
    EXPECT_THROW(g.setEdges({gsp::Edge(7, 1, 1.0)}, false), std::invalid_argument);
}

TYPED_TEST(SetEdges, AFailedCallLeavesTheGraphUnchanged) {
    const RandomEdges r(20, 40, 2);
    TypeParam g(20, false);
    g.setEdges(r.edges, false);
    const Dense before = weightsOf(g);

    EXPECT_THROW(g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(1, 0, 2.0)}, true == false), std::invalid_argument);
    EXPECT_EQ(weightsOf(g), before) << "weights must survive a failed setEdges";
    EXPECT_FALSE(g.isDirected());
    EXPECT_EQ(g.numNodes(), 20u);
}

TYPED_TEST(SetEdges, GeneratorOverloadGivesTheSameGraph) {
    const RandomEdges r(50, 150, 3);
    TypeParam source(50, false);
    source.setEdges(r.edges, false);

    TypeParam copy(50, false);
    auto generator = static_cast<const TypeParam&>(source).iterEdges();
    copy.setEdges(generator, false);
    EXPECT_EQ(weightsOf(copy), weightsOf(source));
}

TYPED_TEST(SetEdges, SetWeightsWithEdgesIsTheSameAsSetEdges) {
    const RandomEdges r(30, 80, 4);
    TypeParam a(30, false), b(30, false);
    a.setEdges(r.edges, false);
    b.setWeights(r.edges, false);
    EXPECT_EQ(weightsOf(a), weightsOf(b));
}

TYPED_TEST(SetEdges, ReplacesWhateverWasThereBefore) {
    TypeParam g(5, false);
    g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(2, 3, 1.0)}, false);
    g.setEdges({gsp::Edge(3, 4, 7.0)}, false);

    Dense expected = Dense::Zero(5, 5);
    expected(3, 4) = expected(4, 3) = 7.0;
    EXPECT_EQ(weightsOf(g), expected);
}

TEST(SetEdgesCost, SparseAssemblyIsLinearInTheNumberOfEdges) {
    // 64k edges already took 6 s with element-wise insertion into the sparse matrix (quadratic, a
    // few minutes for 200k); the linear assembly needs a fraction of a second. The bound is loose.
    const uint32_t n = 100000;
    std::mt19937 rng(5);
    std::uniform_int_distribution<uint32_t> pick(0, n - 1);
    std::vector<gsp::Edge> edges;
    std::set<std::pair<uint32_t, uint32_t>> seen;
    while (edges.size() < 200000) {
        uint32_t i = pick(rng), j = pick(rng);
        if (i == j) continue;
        if (i > j) std::swap(i, j);
        if (seen.insert({i, j}).second) edges.emplace_back(i, j, 1.0);
    }

    gsp::SparseGraph g(n, false);
    const auto start = std::chrono::steady_clock::now();
    g.setEdges(edges, false);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    EXPECT_EQ(g.weights().nonZeros(), 400000);
    EXPECT_LT(seconds, 10.0) << "setEdges took " << seconds << " s";
}
