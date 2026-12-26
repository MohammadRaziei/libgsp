#include "conftest.hpp"

#include "libgsp/EdgeGraph.h"
#include "libgsp/algorithms/SignalOps.h"

namespace {

// path 0 - 1 - 2 with the weights 1.5 and 2.5, and an isolated node 3
template <class G>
G pathGraph() {
    G graph(4);
    graph.setEdges({{0, 1, 1.5}, {1, 2, 2.5}}, false);
    return graph;
}

template <class G>
void checkOperations(int* utest_result) {
    const G graph = pathGraph<G>();
    gsp::Signal<double> x({1, 2, 4, 7});

    EXPECT_EQ(gsp::shift(graph, x).signal()(1), 11.5);
    EXPECT_EQ(gsp::shift(graph, x, gsp::ShiftType::Laplacian).signal()(1), -3.5);
    EXPECT_EQ(gsp::dirichletEnergy(graph, x), 11.5);
    EXPECT_EQ(gsp::totalVariation(graph, x), 6.5);

    x.setMask(1, false);
    x.setMask(3, false);
    EXPECT_FALSE(gsp::shift(graph, x).get(0).has_value());
    EXPECT_EQ(gsp::dirichletEnergy(graph, x), 0.0);
    const auto filled = gsp::interpolate(graph, x);
    EXPECT_NEAR(*filled.get(1), (1.5 * 1 + 2.5 * 4) / 4.0, 1e-12);
    EXPECT_FALSE(filled.get(3).has_value());  // nothing reaches the isolated node
}

}  // namespace

UTEST(SignalOps, SparseGraph) { checkOperations<gsp::SparseGraph>(utest_result); }
UTEST(SignalOps, DenseGraph) { checkOperations<gsp::DenseGraph>(utest_result); }
UTEST(SignalOps, EdgeGraph) { checkOperations<gsp::EdgeGraph>(utest_result); }

UTEST(SignalOps, RejectsDirectedGraphsAndWrongSizes) {
    gsp::SparseGraph graph(2);
    graph.setEdges({{0, 1, 1.0}}, true);
    const gsp::Signal<double> x({1, 2});
    EXPECT_EXCEPTION(gsp::dirichletEnergy(graph, x), std::invalid_argument);
    EXPECT_EXCEPTION(gsp::interpolate(graph, x), std::invalid_argument);
    EXPECT_EXCEPTION(gsp::shift(graph, gsp::Signal<double>({1})), std::invalid_argument);
}

UTEST(SignalOps, IntegerSignalsStayIntegerAndAreRounded) {
    const auto graph = pathGraph<gsp::SparseGraph>();
    const gsp::Signal<int> x({1, 2, 4, 7});
    const gsp::Signal<int> y = gsp::shift(graph, x);
    EXPECT_EQ(y.signal()(1), 12);  // 11.5
}

UTEST(SignalOps, EveryGraphStorageGivesTheSameShift) {
    const auto sparse = pathGraph<gsp::SparseGraph>();
    const auto dense = pathGraph<gsp::DenseGraph>();
    const auto list = pathGraph<gsp::EdgeGraph>();
    gsp::Signal<double> x({1, 2, 4, 7});
    x.setMask(2, false);
    for (const auto type : {gsp::ShiftType::Weights, gsp::ShiftType::Laplacian, gsp::ShiftType::NormalizedWeights,
                            gsp::ShiftType::NormalizedLaplacian}) {
        const auto expected = gsp::shift(sparse, x, type);
        for (const auto& other : {gsp::shift(dense, x, type), gsp::shift(list, x, type)}) {
            for (uint32_t i = 0; i < 4; ++i) {
                EXPECT_EQ(other.get(i).has_value(), expected.get(i).has_value());
                EXPECT_NEAR(other.get(i).value_or(0), expected.get(i).value_or(0), 1e-12);
            }
        }
    }
}

UTEST(SignalOps, SparseGraphLendsItsWeightMatrix) {
    const auto graph = pathGraph<gsp::SparseGraph>();
    gsp::sparsematrix storage;
    EXPECT_EQ(&graph.sparseWeights(storage), &graph.weights());
}

UTEST(SignalOps, InterpolationConvergesOnALongChain) {
    const uint32_t n = 2000;
    gsp::SparseGraph graph(n);
    std::vector<gsp::Edge> edges;
    for (uint32_t i = 0; i + 1 < n; ++i) edges.push_back({i, i + 1, 1.0});
    graph.setEdges(edges, false);

    gsp::Signal<double> x(n);
    for (uint32_t i = 1; i + 1 < n; ++i) x.setMask(i, false);
    x.set(static_cast<int>(n - 1), static_cast<double>(n - 1));

    const auto filled = gsp::interpolate(graph, x);  // the harmonic fill of a chain is a straight line
    for (uint32_t i = 0; i < n; i += 97) EXPECT_NEAR(*filled.get(i), static_cast<double>(i), 1e-6);
}
