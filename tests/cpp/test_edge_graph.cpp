// tests/cpp/test_edge_graph.cpp
//
// EdgeTopology (the edges and the incidence operator) and EdgeGraph (the topology plus a weight per edge,
// as a BaseGraph).

#include <gtest/gtest.h>
#include <Eigen/Dense>

#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

#include "libgsp/EdgeGraph.h"

namespace {

// The path 0 - 1 - 2 - 3 with weights 2, 1, 3, listed out of order and with one edge reversed.
std::vector<gsp::Edge> pathEdges() { return {gsp::Edge(2, 3, 3.0), gsp::Edge(1, 0, 2.0), gsp::Edge(1, 2, 1.0)}; }

gsp::EdgeGraph pathGraph() {
    gsp::EdgeGraph g(4);
    g.setEdges(pathEdges(), false);
    return g;
}

Eigen::MatrixXd pathMatrix() {
    Eigen::MatrixXd W = Eigen::MatrixXd::Zero(4, 4);
    W(0, 1) = W(1, 0) = 2.0;
    W(1, 2) = W(2, 1) = 1.0;
    W(2, 3) = W(3, 2) = 3.0;
    return W;
}

} // namespace

// --- EdgeTopology ------------------------------------------------------------------------------------

TEST(EdgeTopology, ConstructorChecksTheEdgeList) {
    EXPECT_NO_THROW(gsp::EdgeTopology(4, {0, 0, 2}, {1, 3, 3}));
    EXPECT_THROW(gsp::EdgeTopology(4, {0, 0}, {1}), std::invalid_argument) << "sizes differ";
    EXPECT_THROW(gsp::EdgeTopology(4, {1}, {1}), std::invalid_argument) << "self-loop";
    EXPECT_THROW(gsp::EdgeTopology(4, {2}, {1}), std::invalid_argument) << "i > j";
    EXPECT_THROW(gsp::EdgeTopology(4, {0}, {4}), std::invalid_argument) << "out of range";
    EXPECT_THROW(gsp::EdgeTopology(4, {1, 0}, {2, 3}), std::invalid_argument) << "unsorted";
    EXPECT_THROW(gsp::EdgeTopology(4, {0, 0}, {1, 1}), std::invalid_argument) << "duplicate";
}

TEST(EdgeTopology, FindLooksAtTheEdgeInEitherOrder) {
    const gsp::EdgeTopology t(5, {0, 0, 1, 3}, {2, 4, 2, 4});
    EXPECT_EQ(t.find(0, 2), 0);
    EXPECT_EQ(t.find(4, 0), 1);
    EXPECT_EQ(t.find(2, 1), 2);
    EXPECT_EQ(t.find(3, 4), 3);
    EXPECT_FALSE(t.find(0, 1).has_value());
    EXPECT_FALSE(t.find(2, 2).has_value());
    EXPECT_FALSE(t.find(4, 9).has_value());
    EXPECT_FALSE(gsp::EdgeTopology().find(0, 1).has_value());
}

TEST(EdgeTopology, DegreesAndSpreadOnAPath) {
    const gsp::EdgeTopology t(4, {0, 1, 2}, {1, 2, 3});
    Eigen::VectorXd w(3), d, s;
    w << 2.0, 1.0, 3.0;
    t.degrees(w, d);
    EXPECT_EQ(d, (Eigen::VectorXd(4) << 2.0, 3.0, 4.0, 3.0).finished());
    Eigen::VectorXd v(4);
    v << 1.0, 10.0, 100.0, 1000.0;
    t.spread(v, s);
    EXPECT_EQ(s, (Eigen::VectorXd(3) << 11.0, 110.0, 1100.0).finished());
}

// --- EdgeGraph: building it --------------------------------------------------------------------------

TEST(EdgeGraph, SetEdgesSortsNormalisesAndMergesRepeatedEdges) {
    gsp::EdgeGraph g(4);
    auto edges = pathEdges();
    edges.emplace_back(0, 1, 2.0);   // the same edge again, as given first
    edges.emplace_back(3, 2, 3.0);   // and reversed
    g.setEdges(edges, false);

    const auto& t = g.topology();
    ASSERT_EQ(t.size(), 3);
    EXPECT_EQ(g.numEdges(), 3u);
    EXPECT_EQ(g.edgeWeights(), (std::vector<double>{2.0, 1.0, 3.0}));
    EXPECT_EQ((std::pair<int, int>{t.row(0), t.col(0)}), (std::pair<int, int>{0, 1}));
    EXPECT_EQ((std::pair<int, int>{t.row(1), t.col(1)}), (std::pair<int, int>{1, 2}));
    EXPECT_EQ((std::pair<int, int>{t.row(2), t.col(2)}), (std::pair<int, int>{2, 3}));
    EXPECT_FALSE(g.isDirected());
}

TEST(EdgeGraph, SetEdgesRejectsWhatAnUndirectedEdgeListCannotHold) {
    gsp::EdgeGraph g(4);
    EXPECT_THROW(g.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(1, 0, 2.0)}, false), std::invalid_argument) << "unequal weights";
    EXPECT_THROW(g.setEdges({gsp::Edge(2, 2, 1.0)}, false), std::invalid_argument) << "self-loop";
    EXPECT_THROW(g.setEdges({gsp::Edge(0, 4, 1.0)}, false), std::invalid_argument) << "endpoint out of range";
    EXPECT_THROW(g.setEdges(pathEdges(), true), std::invalid_argument) << "directed";
}

TEST(EdgeGraph, ARejectedSetEdgesLeavesTheGraphAsItWas) {
    auto g = pathGraph();
    EXPECT_THROW(g.setEdges({gsp::Edge(0, 3, 5.0), gsp::Edge(3, 0, 6.0)}, false), std::invalid_argument);
    EXPECT_EQ(g.edgeWeights(), (std::vector<double>{2.0, 1.0, 3.0}));
    EXPECT_EQ(g.topology().size(), 3);
}

TEST(EdgeGraph, SetEdgesReplacesTheEdgesAndKeepsZeroWeights) {
    auto g = pathGraph();
    g.setEdges({gsp::Edge(0, 3, 0.0), gsp::Edge(1, 3, 4.0)}, false);
    EXPECT_EQ(g.numEdges(), 2u);
    EXPECT_EQ(g.edgeWeights(), (std::vector<double>{0.0, 4.0}));
}

TEST(EdgeGraph, ConstructorFromTopologyAndWeights) {
    const gsp::EdgeTopology t(4, {0, 1, 2}, {1, 2, 3});
    const gsp::EdgeGraph g(t, {2.0, 1.0, 3.0});
    EXPECT_EQ(g.numNodes(), 4u);
    EXPECT_EQ(g.edgeWeights(), (std::vector<double>{2.0, 1.0, 3.0}));
    EXPECT_THROW(gsp::EdgeGraph(t, {1.0}), std::invalid_argument);
}

TEST(EdgeGraph, AGraphWithoutEdges) {
    const gsp::EdgeGraph g(5);
    EXPECT_EQ(g.numNodes(), 5u);
    EXPECT_EQ(g.numEdges(), 0u);
    EXPECT_TRUE(g.edges().empty());
    EXPECT_EQ(g.degrees(), Eigen::VectorXd::Zero(5));
}

TEST(EdgeGraph, CloneIsIndependentAndMoveKeepsTheEdges) {
    auto g = pathGraph();
    auto copy = g.clone();
    copy.setEdgeWeight(0, 1, 9.0);
    EXPECT_EQ(g.edgeWeights()[0], 2.0);
    EXPECT_EQ(copy.edgeWeights()[0], 9.0);

    gsp::EdgeGraph moved(std::move(copy));
    EXPECT_EQ(moved.numEdges(), 3u);
    EXPECT_EQ(moved.edgeWeights()[0], 9.0);
}

// --- EdgeGraph: as a BaseGraph -----------------------------------------------------------------------

TEST(EdgeGraph, IterEdgesVisitsEachEdgeOnceInStorageOrder) {
    const auto g = pathGraph();
    auto gen = g.iterEdges();
    std::vector<std::array<double, 3>> seen;
    while (auto e = gen.next()) seen.push_back({double(e->source()), double(e->target()), e->weight()});
    EXPECT_EQ(seen, (std::vector<std::array<double, 3>>{{0, 1, 2}, {1, 2, 1}, {2, 3, 3}}));

    gen.reset();
    EXPECT_TRUE(gen.next().has_value());
}

TEST(EdgeGraph, IterEdgesSkipsEdgesAtOrBelowTheThreshold) {
    gsp::EdgeGraph g(4);
    g.setEdges({gsp::Edge(0, 1, 0.0), gsp::Edge(1, 2, 1.0), gsp::Edge(2, 3, 3.0)}, false);
    EXPECT_EQ(g.edges().size(), 2u) << "zero weight is not visited by default";
    EXPECT_EQ(g.edges(1.0).size(), 1u);
    EXPECT_EQ(g.edges(-1.0).size(), 3u) << "a negative threshold visits every stored edge";
}

TEST(EdgeGraph, EdgesAreReadThroughTheBaseGraphInterface) {
    const auto g = pathGraph();
    const gsp::BaseGraph& base = g;
    const auto edges = base.edges();
    ASSERT_EQ(edges.size(), 3u);
    EXPECT_EQ(edges[1].source(), 1u);
    EXPECT_EQ(edges[1].target(), 2u);
    EXPECT_EQ(edges[1].weight(), 1.0);
}

TEST(EdgeGraph, WritingThroughAnEdgeRefChangesTheWeight) {
    auto g = pathGraph();
    auto gen = g.iterEdges();
    while (auto e = gen.next()) *e = e->weight() * 10.0;
    EXPECT_EQ(g.edgeWeights(), (std::vector<double>{20.0, 10.0, 30.0}));

    auto again = g.iterEdges();
    auto first = again.next();
    auto snapshot = first->detach();
    snapshot = 99.0;
    EXPECT_EQ(g.edgeWeights()[0], 20.0) << "a detached copy is not tied to the graph";
    EXPECT_FALSE(first->isDetached());
}

TEST(EdgeGraph, SetEdgeWeightTakesTheEdgeInEitherOrder) {
    auto g = pathGraph();
    g.setEdgeWeight(2, 1, 7.0);
    EXPECT_EQ(g.edgeWeights(), (std::vector<double>{2.0, 7.0, 3.0}));
    EXPECT_THROW(g.setEdgeWeight(0, 2, 1.0), std::invalid_argument) << "not an edge";
    EXPECT_THROW(g.setEdgeWeight(1, 1, 1.0), std::invalid_argument) << "self-loop";
    EXPECT_THROW(g.setEdgeWeight(0, 9, 1.0), std::invalid_argument) << "out of range";
}

TEST(EdgeGraph, DegreesAreTheWeightedNodeDegrees) {
    const auto g = pathGraph();
    EXPECT_EQ(g.degrees(), (Eigen::VectorXd(4) << 2.0, 3.0, 4.0, 3.0).finished());
}

// --- EdgeGraph::to -----------------------------------------------------------------------------------

template <class G>
class EdgeGraphTo : public ::testing::Test {};
using TargetGraphs = ::testing::Types<gsp::SparseGraph, gsp::DenseGraph>;
TYPED_TEST_SUITE(EdgeGraphTo, TargetGraphs);

TYPED_TEST(EdgeGraphTo, GivesTheSameGraphAsAMatrixGraph) {
    const auto g = pathGraph();
    const TypeParam other = g.template to<TypeParam>();
    EXPECT_FALSE(other.isDirected());
    EXPECT_EQ(other.numNodes(), 4u);
    EXPECT_EQ(Eigen::MatrixXd(other.weights()), pathMatrix());
    EXPECT_EQ(other.degrees(), g.degrees().template cast<typename TypeParam::scalar_type>());
}

TYPED_TEST(EdgeGraphTo, WorksOnAGraphWrittenThroughAnEdgeRef) {
    auto g = pathGraph();
    auto gen = g.iterEdges();
    auto first = gen.next();
    *first = 5.0;
    const TypeParam other = g.template to<TypeParam>();
    EXPECT_EQ(Eigen::MatrixXd(other.weights())(1, 0), 5.0);
}

TEST(EdgeGraph, ToAcceptsTheGraphTypeOrItsMatrixType) {
    const auto g = pathGraph();
    const auto by_graph = g.to<gsp::DenseGraph>();
    const auto by_matrix = g.to<gsp::densematrix>();
    const auto sparse = g.toSparse();
    const auto dense = g.toDense();
    static_assert(std::is_same_v<std::remove_cv_t<decltype(by_graph)>, std::remove_cv_t<decltype(by_matrix)>>);
    EXPECT_EQ(Eigen::MatrixXd(by_graph.weights()), pathMatrix());
    EXPECT_EQ(Eigen::MatrixXd(by_matrix.weights()), pathMatrix());
    EXPECT_EQ(Eigen::MatrixXd(sparse.weights()), pathMatrix());
    EXPECT_EQ(Eigen::MatrixXd(dense.weights()), pathMatrix());
}

TEST(EdgeGraph, ToLeavesOutEdgesAtOrBelowTheThreshold) {
    const auto g = pathGraph();
    Eigen::MatrixXd expected = pathMatrix();
    expected(1, 2) = expected(2, 1) = 0.0;
    EXPECT_EQ(Eigen::MatrixXd(g.to<gsp::SparseGraph>(1.0).weights()), expected);
}

TEST(EdgeGraph, ToGivesTheLaplacianOfThePath) {
    const auto g = pathGraph();
    const Eigen::MatrixXd L = g.toSparse().laplacian();
    Eigen::MatrixXd expected = -pathMatrix();
    expected.diagonal() << 2.0, 3.0, 4.0, 3.0;
    EXPECT_EQ(L, expected);
}

// --- BaseGraph::to: every graph converts to every other -----------------------------------------------

namespace {

template <class G>
G pathMatrixGraph() {
    G g(4, false);
    g.setEdges(pathEdges(), false);
    return g;
}

void expectIsThePath(const gsp::EdgeGraph& g) {
    EXPECT_EQ(g.numEdges(), 3u);
    EXPECT_EQ(g.edgeWeights(), (std::vector<double>{2.0, 1.0, 3.0}));
    EXPECT_FALSE(g.isDirected());
}

} // namespace

TEST(GraphTo, AMatrixGraphBecomesAnEdgeGraph) {
    expectIsThePath(pathMatrixGraph<gsp::SparseGraph>().to<gsp::EdgeGraph>());
    expectIsThePath(pathMatrixGraph<gsp::DenseGraph>().to<gsp::EdgeGraph>());
}

TEST(GraphTo, AMatrixGraphBecomesTheOtherMatrixGraph) {
    EXPECT_EQ(Eigen::MatrixXd(pathMatrixGraph<gsp::SparseGraph>().to<gsp::DenseGraph>().weights()), pathMatrix());
    EXPECT_EQ(Eigen::MatrixXd(pathMatrixGraph<gsp::DenseGraph>().to<gsp::SparseGraph>().weights()), pathMatrix());
    EXPECT_EQ(Eigen::MatrixXd(pathMatrixGraph<gsp::DenseGraph>().to<gsp::densematrix>().weights()), pathMatrix());
}

TEST(GraphTo, TheTargetIsChosenAtTheCallThroughABaseGraphToo) {
    const auto g = pathGraph();
    const gsp::BaseGraph& base = g;
    EXPECT_EQ(Eigen::MatrixXd(base.to<gsp::SparseGraph>().weights()), pathMatrix());
    expectIsThePath(base.to<gsp::EdgeGraph>());
}

TEST(GraphTo, EdgeGraphToEdgeGraphIsACopy) {
    const auto g = pathGraph();
    auto copy = g.to<gsp::EdgeGraph>();
    expectIsThePath(copy);
    copy.setEdgeWeight(0, 1, 9.0);
    EXPECT_EQ(g.edgeWeights()[0], 2.0);
}

TEST(GraphTo, RoundTripThroughAnEdgeGraphKeepsTheMatrix) {
    const auto sparse = pathMatrixGraph<gsp::SparseGraph>();
    const auto back = sparse.to<gsp::EdgeGraph>().to<gsp::DenseGraph>();
    EXPECT_EQ(Eigen::MatrixXd(back.weights()), pathMatrix());
}

TEST(GraphTo, AnEdgeGraphHasNoDirectionAndNoSelfLoops) {
    gsp::SparseGraph directed(3, true);
    directed.setEdges({gsp::Edge(0, 1, 1.0)}, true);
    EXPECT_THROW(directed.to<gsp::EdgeGraph>(), std::invalid_argument);

    gsp::SparseGraph loop(3, false);
    loop.setEdges({gsp::Edge(0, 1, 1.0), gsp::Edge(2, 2, 1.0)}, false);
    EXPECT_THROW(loop.to<gsp::EdgeGraph>(), std::invalid_argument);
}

// --- EdgeGraph::toDense ------------------------------------------------------------------------------

TEST(EdgeGraph, ToDenseIsTheSameAsToDenseGraphThroughTheGenericPath) {
    const auto g = pathGraph();
    EXPECT_EQ(Eigen::MatrixXd(g.toDense().weights()), Eigen::MatrixXd(g.to<gsp::DenseGraph>().weights()));
    EXPECT_EQ(Eigen::MatrixXd(g.toDense().weights()), pathMatrix());
}

TEST(EdgeGraph, ToDenseLeavesOutEdgesAtOrBelowTheThresholdAndKeepsTheVertexData) {
    gsp::EdgeGraph g(4);
    g.setEdges({gsp::Edge(0, 1, 0.0), gsp::Edge(1, 2, 1.0), gsp::Edge(2, 3, 3.0)}, false);
    Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(4, 4);
    expected(1, 2) = expected(2, 1) = 1.0;
    expected(2, 3) = expected(3, 2) = 3.0;
    EXPECT_EQ(Eigen::MatrixXd(g.toDense().weights()), expected);
    EXPECT_FALSE(g.toDense().isDirected());
    EXPECT_EQ(g.toDense().numNodes(), 4u);
}
