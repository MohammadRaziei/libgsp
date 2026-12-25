#include <algorithm>
#include <iterator>
#include <vector>

#include "conftest.hpp"

#include "libgsp/EdgeGraph.h"
#include "libgsp/Graph.h"

namespace {

template <class G>
bool rangeMatchesEdges() {
    G g(4);
    g.setEdges({{0, 1, 1.0}, {1, 2, 2.0}, {2, 3, 3.0}}, false);
    std::vector<double> weights;
    for (const auto& e : g.edgeRange()) weights.push_back(e.weight());
    const auto range = g.edgeRange();
    const auto heavy = std::count_if(range.begin(), range.end(), [](const gsp::Edge& e) { return e.weight() > 1.5; });
    const std::vector<gsp::Edge> copy(range.begin(), range.end());
    const G empty(3);
    const auto none = empty.edgeRange();
    return weights.size() == 3 && heavy == 2 && copy.size() == g.edges().size() && none.begin() == none.end() &&
           std::distance(range.begin(), range.end()) == 3;  // a range can be walked again
}

}  // namespace

TEST(EdgeRange, AllGraphTypes) {
    EXPECT_TRUE(rangeMatchesEdges<gsp::SparseGraph>());
    EXPECT_TRUE(rangeMatchesEdges<gsp::DenseGraph>());
    EXPECT_TRUE(rangeMatchesEdges<gsp::EdgeGraph>());
}
