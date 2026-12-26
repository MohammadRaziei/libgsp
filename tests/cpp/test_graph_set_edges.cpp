// tests/cpp/test_graph_set_edges.cpp
//
// Graph::setEdges (vector and generator overloads) on sparse and dense graphs: semantics, errors,
// the strong exception guarantee, and linear cost.

#include "conftest.hpp"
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

} // namespace

template <class TypeParam>
static void SetEdges_UndirectedEdgesAreMirrored(int* utest_result) {
    const RandomEdges r(60, 200, 1);
    TypeParam g(60);
    g.setDirected(false);
    g.setEdges(r.edges, false);

    EXPECT_FALSE(g.isDirected());
    EXPECT_EQ(weightsOf(g), r.matrix);
}
UTEST(SetEdges, UndirectedEdgesAreMirrored_SparseGraph) { SetEdges_UndirectedEdgesAreMirrored<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, UndirectedEdgesAreMirrored_DenseGraph) { SetEdges_UndirectedEdgesAreMirrored<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void SetEdges_DirectedEdgesAreNotMirroredAndTheLastOneWins(int* utest_result) {
    TypeParam g(4);
    g.setEdges({gsp::Edge(0, 1, 2.0), gsp::Edge(1, 2, 3.0), gsp::Edge(0, 1, 5.0)}, true);

    Dense expected = Dense::Zero(4, 4);
    expected(0, 1) = 5.0;   // overwritten by the later edge
    expected(1, 2) = 3.0;
    EXPECT_TRUE(g.isDirected());
    EXPECT_EQ(weightsOf(g), expected);
}
UTEST(SetEdges, DirectedEdgesAreNotMirroredAndTheLastOneWins_SparseGraph) { SetEdges_DirectedEdgesAreNotMirroredAndTheLastOneWins<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, DirectedEdgesAreNotMirroredAndTheLastOneWins_DenseGraph) { SetEdges_DirectedEdgesAreNotMirroredAndTheLastOneWins<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void SetEdges_ZeroWeightEdgesAndSelfLoopsAndMirroredDuplicates(int* utest_result) {
    TypeParam g(4);
    g.setDirected(false);
    // (1,0) repeats (0,1) with the same weight: allowed. (2,3) has weight 0: skipped. (3,3): self-loop.
    g.setEdges({gsp::Edge(0, 1, 2.0), gsp::Edge(1, 0, 2.0), gsp::Edge(2, 3, 0.0), gsp::Edge(3, 3, 4.0)}, false);

    Dense expected = Dense::Zero(4, 4);
    expected(0, 1) = expected(1, 0) = 2.0;
    expected(3, 3) = 4.0;
    EXPECT_EQ(weightsOf(g), expected);
}
UTEST(SetEdges, ZeroWeightEdgesAndSelfLoopsAndMirroredDuplicates_SparseGraph) { SetEdges_ZeroWeightEdgesAndSelfLoopsAndMirroredDuplicates<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, ZeroWeightEdgesAndSelfLoopsAndMirroredDuplicates_DenseGraph) { SetEdges_ZeroWeightEdgesAndSelfLoopsAndMirroredDuplicates<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void SetEdges_UndirectedEdgeGivenTwiceWithDifferentWeightsThrows(int* utest_result) {
    TypeParam g(3);
    g.setDirected(false);
    EXPECT_EXCEPTION(g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(1, 0, 2.0)}, false), std::invalid_argument);
    EXPECT_EXCEPTION(g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(0, 1, 2.0)}, false), std::invalid_argument);
}
UTEST(SetEdges, UndirectedEdgeGivenTwiceWithDifferentWeightsThrows_SparseGraph) { SetEdges_UndirectedEdgeGivenTwiceWithDifferentWeightsThrows<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, UndirectedEdgeGivenTwiceWithDifferentWeightsThrows_DenseGraph) { SetEdges_UndirectedEdgeGivenTwiceWithDifferentWeightsThrows<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void SetEdges_EndpointsMustBeNodes(int* utest_result) {
    TypeParam g(3);
    g.setDirected(false);
    EXPECT_EXCEPTION(g.setEdges({gsp::Edge(0, 3, 1.0)}, false), std::invalid_argument);
    EXPECT_EXCEPTION(g.setEdges({gsp::Edge(7, 1, 1.0)}, false), std::invalid_argument);
}
UTEST(SetEdges, EndpointsMustBeNodes_SparseGraph) { SetEdges_EndpointsMustBeNodes<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, EndpointsMustBeNodes_DenseGraph) { SetEdges_EndpointsMustBeNodes<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void SetEdges_AFailedCallLeavesTheGraphUnchanged(int* utest_result) {
    const RandomEdges r(20, 40, 2);
    TypeParam g(20);
    g.setDirected(false);
    g.setEdges(r.edges, false);
    const Dense before = weightsOf(g);

    EXPECT_EXCEPTION(g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(1, 0, 2.0)}, true == false), std::invalid_argument);
    EXPECT_EQ_MSG(weightsOf(g), before, "weights must survive a failed setEdges");
    EXPECT_FALSE(g.isDirected());
    EXPECT_EQ(g.numNodes(), 20u);
}
UTEST(SetEdges, AFailedCallLeavesTheGraphUnchanged_SparseGraph) { SetEdges_AFailedCallLeavesTheGraphUnchanged<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, AFailedCallLeavesTheGraphUnchanged_DenseGraph) { SetEdges_AFailedCallLeavesTheGraphUnchanged<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void SetEdges_GeneratorOverloadGivesTheSameGraph(int* utest_result) {
    const RandomEdges r(50, 150, 3);
    TypeParam source(50);
    source.setDirected(false);
    source.setEdges(r.edges, false);

    TypeParam copy(50);
    copy.setDirected(false);
    auto generator = static_cast<const TypeParam&>(source).iterEdges();
    copy.setEdges(generator, false);
    EXPECT_EQ(weightsOf(copy), weightsOf(source));
}
UTEST(SetEdges, GeneratorOverloadGivesTheSameGraph_SparseGraph) { SetEdges_GeneratorOverloadGivesTheSameGraph<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, GeneratorOverloadGivesTheSameGraph_DenseGraph) { SetEdges_GeneratorOverloadGivesTheSameGraph<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void SetEdges_SetWeightsWithEdgesIsTheSameAsSetEdges(int* utest_result) {
    const RandomEdges r(30, 80, 4);
    TypeParam a(30);
    a.setDirected(false);
    TypeParam b(30);
    b.setDirected(false);
    a.setEdges(r.edges, false);
    b.setWeights(r.edges, false);
    EXPECT_EQ(weightsOf(a), weightsOf(b));
}
UTEST(SetEdges, SetWeightsWithEdgesIsTheSameAsSetEdges_SparseGraph) { SetEdges_SetWeightsWithEdgesIsTheSameAsSetEdges<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, SetWeightsWithEdgesIsTheSameAsSetEdges_DenseGraph) { SetEdges_SetWeightsWithEdgesIsTheSameAsSetEdges<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void SetEdges_ReplacesWhateverWasThereBefore(int* utest_result) {
    TypeParam g(5);
    g.setDirected(false);
    g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(2, 3, 1.0)}, false);
    g.setEdges({gsp::Edge(3, 4, 7.0)}, false);

    Dense expected = Dense::Zero(5, 5);
    expected(3, 4) = expected(4, 3) = 7.0;
    EXPECT_EQ(weightsOf(g), expected);
}
UTEST(SetEdges, ReplacesWhateverWasThereBefore_SparseGraph) { SetEdges_ReplacesWhateverWasThereBefore<gsp::SparseGraph>(utest_result); }
UTEST(SetEdges, ReplacesWhateverWasThereBefore_DenseGraph) { SetEdges_ReplacesWhateverWasThereBefore<gsp::DenseGraph>(utest_result); }

UTEST(SetEdgesCost, SparseAssemblyIsLinearInTheNumberOfEdges) {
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

    gsp::SparseGraph g(n);
    g.setDirected(false);
    const auto start = std::chrono::steady_clock::now();
    g.setEdges(edges, false);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    EXPECT_EQ(g.weights().nonZeros(), 400000);
    EXPECT_LT_MSG(seconds, 10.0, message("setEdges took ", seconds, " s").c_str());
}
