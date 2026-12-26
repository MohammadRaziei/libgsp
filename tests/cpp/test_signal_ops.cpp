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
void checkOperations() {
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

TEST(SignalOps, SparseGraph) { checkOperations<gsp::SparseGraph>(); }
TEST(SignalOps, DenseGraph) { checkOperations<gsp::DenseGraph>(); }
TEST(SignalOps, EdgeGraphUsesTheGenericShift) { checkOperations<gsp::EdgeGraph>(); }

TEST(SignalOps, RejectsDirectedGraphsAndWrongSizes) {
    gsp::SparseGraph graph(2);
    graph.setEdges({{0, 1, 1.0}}, true);
    const gsp::Signal<double> x({1, 2});
    EXPECT_THROW(gsp::dirichletEnergy(graph, x), std::invalid_argument);
    EXPECT_THROW(gsp::interpolate(graph, x), std::invalid_argument);
    EXPECT_THROW(gsp::shift(graph, gsp::Signal<double>({1})), std::invalid_argument);
}
