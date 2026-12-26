#include <algorithm>
#include <vector>

#include "conftest.hpp"

#include "libgsp/EdgeGraph.h"
#include "libgsp/Graph.h"
#include "libgsp/GraphOps.h"
#include "libgsp/algorithms/Paths.h"

namespace {

template <class G>
bool generatorIsARange() {
    G g(4);
    g.setEdges({{0, 1, 1.0}, {1, 2, 2.0}, {2, 3, 3.0}}, false);
    for (auto& e : g.iterEdges()) e = 10.0 * e.weight();  // a graph that is not const: writes through

    const G& view = g;
    double sum = 0;
    for (const auto& e : view.iterEdges()) sum += e.weight();
    auto range = view.iterEdges();
    const auto heavy = std::count_if(range.begin(), range.end(), [](const gsp::Edge& e) { return e.weight() > 15; });
    const std::vector<gsp::Edge> copy(range.begin(), range.end());  // begin() starts over
    const G empty(3);
    const auto none = empty.iterEdges();
    return sum == 60.0 && heavy == 2 && copy.size() == 3 && none.begin() == none.end();
}

// copies of a generator move on their own, so traversals of one graph (or one generator) can be nested
template <class G>
bool copiesAreIndependent() {
    G g(4);
    g.setEdges({{0, 1, 1.0}, {1, 2, 2.0}, {2, 3, 3.0}}, false);
    const G& view = g;
    auto first = view.iterEdges();
    first.next();
    auto second = first;
    second.next();
    int pairs = 0;
    for (const auto& a : second) {
        for (const auto& b : second) pairs += a.source() < 4 && b.source() < 4;
    }
    return pairs == 9 && first.next()->weight() == 2.0 && second.next()->weight() == 3.0;
}

// the searches read the matrices directly; they must agree with the edge list, directed or not
bool searchesAgree(bool directed) {
    const std::uint32_t n = 60;
    std::vector<gsp::Edge> edges;
    for (std::uint32_t i = 0; i < n; ++i) {
        for (std::uint32_t j = i + 1; j < n; ++j) {
            if ((i * 31 + j * 17) % 11 == 0) edges.emplace_back(directed && (i + j) % 2 ? j : i, directed && (i + j) % 2 ? i : j, 1.0 + (i * j) % 7);
        }
    }
    gsp::SparseGraph sparse(n);
    gsp::DenseGraph dense(n);
    sparse.setEdges(edges, directed);
    dense.setEdges(edges, directed);
    const auto a = gsp::algorithms::dijkstra(sparse, 0).distance;
    bool ok = a == gsp::algorithms::dijkstra(dense, 0).distance;
    ok = ok && gsp::algorithms::bfs(sparse, 0).distance == gsp::algorithms::bfs(dense, 0).distance;
    if (!directed) {
        gsp::EdgeGraph list(n);
        list.setEdges(edges, false);
        ok = ok && a == gsp::algorithms::dijkstra(list, 0).distance;
    }
    return ok;
}

// forEachEdge gives the edges of iterEdges, in the same order
template <class G>
bool forEachMatchesIterEdges() {
    G g(5);
    g.setEdges({{3, 0, 1.0}, {1, 2, -2.0}, {2, 4, 0.5}}, false);
    std::vector<double> seen, expected;
    gsp::forEachEdge(g, [&](std::uint32_t s, std::uint32_t t, double w) { seen.insert(seen.end(), {double(s), double(t), w}); }, 0.7);
    const G& view = g;
    for (const auto& e : view.iterEdges(0.7)) expected.insert(expected.end(), {double(e.source()), double(e.target()), e.weight()});
    return seen.size() == 6 && seen == expected;
}

}  // namespace

UTEST(EdgeRange, AllGraphTypes) {
    EXPECT_TRUE(generatorIsARange<gsp::SparseGraph>());
    EXPECT_TRUE(generatorIsARange<gsp::DenseGraph>());
    EXPECT_TRUE(generatorIsARange<gsp::EdgeGraph>());
}

UTEST(EdgeRange, CopiesAreIndependent) {
    EXPECT_TRUE(copiesAreIndependent<gsp::SparseGraph>());
    EXPECT_TRUE(copiesAreIndependent<gsp::DenseGraph>());
    EXPECT_TRUE(copiesAreIndependent<gsp::EdgeGraph>());
}

UTEST(GraphPaths, StorageTypesAgree) {
    EXPECT_TRUE(searchesAgree(false));
    EXPECT_TRUE(searchesAgree(true));
}

UTEST(EdgeRange, ForEachEdge) {
    EXPECT_TRUE(forEachMatchesIterEdges<gsp::SparseGraph>());
    EXPECT_TRUE(forEachMatchesIterEdges<gsp::DenseGraph>());
    EXPECT_TRUE(forEachMatchesIterEdges<gsp::EdgeGraph>());
}

UTEST(Edge, VectorOfEdgesCanBeSorted) {
    gsp::SparseGraph g(4);
    g.setEdges({{0, 1, 3.0}, {1, 2, 1.0}, {2, 3, 2.0}}, false);
    auto edges = g.edges();
    std::sort(edges.begin(), edges.end(), [](const gsp::Edge& a, const gsp::Edge& b) { return a.weight() < b.weight(); });
    EXPECT_EQ(edges[0].source(), 1u);
    EXPECT_EQ(edges[2].weight(), 3.0);
}

UTEST(Edge, AssignedHandleIsDetached) {
    gsp::SparseGraph g(4);
    g.setEdges({{0, 1, 3.0}}, false);
    auto it = g.iterEdges();
    auto ref = it.next();
    gsp::Edge& as_edge = *ref;
    as_edge = gsp::Edge(2, 3, 9.0);
    EXPECT_TRUE(ref->isDetached());
    *ref = 5.0;
    EXPECT_EQ(g.edges().size(), 1u);
    EXPECT_EQ(g.edges()[0].weight(), 3.0);
}
