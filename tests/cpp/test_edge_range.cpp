#include <algorithm>
#include <vector>

#include "conftest.hpp"

#include "libgsp/EdgeGraph.h"
#include "libgsp/Graph.h"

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

}  // namespace

TEST(EdgeRange, AllGraphTypes) {
    EXPECT_TRUE(generatorIsARange<gsp::SparseGraph>());
    EXPECT_TRUE(generatorIsARange<gsp::DenseGraph>());
    EXPECT_TRUE(generatorIsARange<gsp::EdgeGraph>());
}
