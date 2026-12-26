#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "conftest.hpp"

#include "libgsp/EdgeGraph.h"
#include "libgsp/Graph.h"
#include "libgsp/GraphOps.h"
#include "libgsp/algorithms/Paths.h"

namespace {

using Vertices = std::vector<std::uint32_t>;

// 0-1 (4), 0-2 (1), 2-1 (2), 1-3 (5); vertex 4 is isolated
template <class G>
G sample() {
    G g(5);
    g.setEdges({{0, 1, 4.0}, {0, 2, 1.0}, {2, 1, 2.0}, {1, 3, 5.0}}, false);
    return g;
}

// every check runs on the three graph types
template <class G>
bool pathsAreRight() {
    const G g = sample<G>();
    const auto d = gsp::algorithms::dijkstra(g, 0);
    const auto b = gsp::algorithms::bfs(g, 0);
    const auto a = gsp::algorithms::astar(g, 3, 0, [](std::uint32_t) { return 0.0; });
    return d.distance[3] == 8.0 && d.path(3) == Vertices{0, 2, 1, 3} && d.path(4).empty() && b.distance[3] == 2.0 &&
           a.cost == 8.0 && a.vertices == Vertices{3, 1, 2, 0};
}

template <class G>
bool transformsAreRight() {
    G g = sample<G>();
    gsp::transformWeights(g, [](double w) { return 10.0 * w; });
    bool ok = gsp::algorithms::dijkstra(g, 0).distance[3] == 80.0;
    gsp::transformWeights(g, [](const gsp::Edge& e) { return e.weight() / 10.0; });
    gsp::filterEdges(g, [](const gsp::Edge& e) { return e.weight() != 2.0; });
    return ok && g.edges().size() == 3 && gsp::algorithms::dijkstra(g, 0).distance[3] == 9.0;
}

template <class G>
bool throwingTransformKeepsWeights() {
    G g = sample<G>();
    int calls = 0;
    try {
        gsp::transformWeights(g, [&calls](double) -> double {
            if (++calls == 3) throw std::runtime_error("stop");
            return 100.0;
        });
    } catch (const std::runtime_error&) {
        return gsp::algorithms::dijkstra(g, 0).distance[3] == 8.0;
    }
    return false;
}

template <class G>
bool subgraphIsRight() {
    G g = sample<G>();
    g.setNames({"a", "b", "c", "d", "e"});
    g.setCoord(3, 1.0, 2.0, 3.0);
    const G sub = gsp::inducedSubgraph(g, {3, 1, 2});
    bool threw = false;
    try {
        gsp::inducedSubgraph(g, {1, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    return threw && sub.numNodes() == 3 && !sub.isDirected() && sub.edges().size() == 2 && sub.name(0) == "d" &&
           sub.coords()(0, 2) == 3.0 && gsp::algorithms::dijkstra(sub, 0).distance[2] == 7.0;
}

}  // namespace

UTEST(GraphPaths, ShortestPaths_SparseGraph) { EXPECT_TRUE(pathsAreRight<gsp::SparseGraph>()); }
UTEST(GraphPaths, ShortestPaths_DenseGraph) { EXPECT_TRUE(pathsAreRight<gsp::DenseGraph>()); }
UTEST(GraphPaths, ShortestPaths_EdgeGraph) { EXPECT_TRUE(pathsAreRight<gsp::EdgeGraph>()); }

UTEST(GraphOps, TransformAndFilter_SparseGraph) { EXPECT_TRUE(transformsAreRight<gsp::SparseGraph>()); }
UTEST(GraphOps, TransformAndFilter_DenseGraph) { EXPECT_TRUE(transformsAreRight<gsp::DenseGraph>()); }
UTEST(GraphOps, TransformAndFilter_EdgeGraph) { EXPECT_TRUE(transformsAreRight<gsp::EdgeGraph>()); }

UTEST(GraphOps, ThrowingTransformKeepsWeights_SparseGraph) { EXPECT_TRUE(throwingTransformKeepsWeights<gsp::SparseGraph>()); }
UTEST(GraphOps, ThrowingTransformKeepsWeights_DenseGraph) { EXPECT_TRUE(throwingTransformKeepsWeights<gsp::DenseGraph>()); }
UTEST(GraphOps, ThrowingTransformKeepsWeights_EdgeGraph) { EXPECT_TRUE(throwingTransformKeepsWeights<gsp::EdgeGraph>()); }

UTEST(GraphOps, InducedSubgraph_SparseGraph) { EXPECT_TRUE(subgraphIsRight<gsp::SparseGraph>()); }
UTEST(GraphOps, InducedSubgraph_DenseGraph) { EXPECT_TRUE(subgraphIsRight<gsp::DenseGraph>()); }
UTEST(GraphOps, InducedSubgraph_EdgeGraph) { EXPECT_TRUE(subgraphIsRight<gsp::EdgeGraph>()); }

UTEST(GraphPaths, DirectedEdgesAreOneWay) {
    gsp::SparseGraph g(2);
    g.setEdges({{0, 1, 1.0}}, true);
    EXPECT_TRUE(gsp::algorithms::dijkstra(g, 1).path(0).empty());
}

UTEST(GraphPaths, NegativeWeightThrows) {
    gsp::SparseGraph g(2);
    g.setEdges({{0, 1, -1.0}}, true);
    EXPECT_EXCEPTION(gsp::algorithms::dijkstra(g, 0), std::invalid_argument);
}

// admissible but inconsistent: vertex 1 is reached first by the longer way and must be opened again
UTEST(GraphPaths, AStarWithInconsistentHeuristic) {
    gsp::SparseGraph g(4);
    g.setEdges({{0, 1, 3.0}, {0, 2, 1.0}, {2, 1, 1.0}, {1, 3, 5.0}}, true);
    const auto p = gsp::algorithms::astar(g, 0, 3, [](std::uint32_t v) { return v == 2 ? 6.0 : 0.0; });
    EXPECT_EQ(p.cost, 7.0);
}
