// tests/cpp/test_edge_ref.cpp
//
// Contract of gsp::Edge (a plain value) and gsp::EdgeRef (the write-through edge of a graph).

#include <gtest/gtest.h>
#include <Eigen/Dense>

#include <type_traits>
#include <vector>

#include "libgsp/Graph.h"

static_assert(std::is_base_of_v<gsp::Edge, gsp::EdgeRef>);
static_assert(std::has_virtual_destructor_v<gsp::Edge>);
static_assert(std::is_copy_constructible_v<gsp::Edge>);
// Not assignable: `Edge& e = edge_ref; e = other_edge;` must not compile (it would skip the write-through).
static_assert(!std::is_copy_assignable_v<gsp::Edge>);
static_assert(!std::is_copy_assignable_v<gsp::EdgeRef>);
// The edge handed out by a non-const generator is an EdgeRef, by a const generator a plain Edge.
static_assert(std::is_same_v<decltype(std::declval<gsp::EdgeGenerator&>().next()), std::optional<gsp::EdgeRef>>);
static_assert(std::is_same_v<decltype(std::declval<gsp::ConstEdgeGenerator&>().next()), std::optional<gsp::Edge>>);

namespace {

// Code written against the base class, called with an EdgeRef.
void bump(gsp::Edge& e) { e += 1.0; }

template <class G>
G makeGraph() {
    G g(4, false);
    g.setEdges({gsp::Edge(0, 1, 2.0), gsp::Edge(1, 2, 3.0), gsp::Edge(2, 3, 4.0)}, false);
    return g;
}

template <class G>
double weightAt(const G& g, uint32_t i, uint32_t j) { return Eigen::MatrixXd(g.weights())(i, j); }

template <class G>
class EdgeRefTest : public ::testing::Test {};
using GraphTypes = ::testing::Types<gsp::SparseGraph, gsp::DenseGraph>;
TYPED_TEST_SUITE(EdgeRefTest, GraphTypes);

} // namespace

TEST(EdgeValue, IsAPlainValueUnrelatedToAnyGraph) {
    gsp::Edge e(1, 2, 3.0);
    EXPECT_TRUE(e.isDetached());
    e = 4.0;
    e += 1.0;
    e *= 2.0;
    EXPECT_DOUBLE_EQ(e.weight(), 10.0);
    EXPECT_EQ(e.source(), 1u);
    EXPECT_EQ(e.target(), 2u);

    const gsp::Edge copy = e;   // copyable
    EXPECT_DOUBLE_EQ(copy.weight(), 10.0);

    std::vector<gsp::Edge> v;
    v.emplace_back(0, 1, 1.0);
    v.push_back(e);
    EXPECT_EQ(v.size(), 2u);
}

TYPED_TEST(EdgeRefTest, NonConstGeneratorHandsOutWriteThroughHandles) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    EXPECT_FALSE(e->isDetached());

    const double before = e->weight();
    *e = before + 10.0;
    EXPECT_DOUBLE_EQ(weightAt(g, e->source(), e->target()), before + 10.0);
}

TYPED_TEST(EdgeRefTest, WritingThroughABaseReferenceReachesTheGraph) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    const double before = weightAt(g, e->source(), e->target());

    bump(*e);   // an Edge& that really is an EdgeRef: setWeight is virtual

    EXPECT_DOUBLE_EQ(weightAt(g, e->source(), e->target()), before + 1.0);
    EXPECT_DOUBLE_EQ(e->weight(), before + 1.0);
}

TYPED_TEST(EdgeRefTest, ConstGeneratorHandsOutDetachedValues) {
    auto g = makeGraph<TypeParam>();
    auto gen = static_cast<const TypeParam&>(g).iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    EXPECT_TRUE(e->isDetached());

    const double before = weightAt(g, e->source(), e->target());
    *e = before + 10.0;   // changes only the local value
    EXPECT_DOUBLE_EQ(weightAt(g, e->source(), e->target()), before);
}

TYPED_TEST(EdgeRefTest, CopyingAnEdgeRefGivesADetachedSnapshot) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    const double before = weightAt(g, e->source(), e->target());

    gsp::Edge snapshot = *e;             // slicing copy
    snapshot.setWeight(before + 5.0);
    gsp::Edge detached = e->detach();
    detached.setWeight(before + 6.0);

    EXPECT_TRUE(snapshot.isDetached());
    EXPECT_TRUE(detached.isDetached());
    EXPECT_DOUBLE_EQ(weightAt(g, e->source(), e->target()), before);
    EXPECT_DOUBLE_EQ(e->weight(), before);
}

TYPED_TEST(EdgeRefTest, EachHandleKeepsItsOwnEdgeWhenTheGeneratorMovesOn) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges();
    auto first = gen.next();
    auto second = gen.next();
    ASSERT_TRUE(first.has_value() && second.has_value());
    const double w_second = weightAt(g, second->source(), second->target());

    *first = 42.0;   // written after the generator already moved on

    EXPECT_DOUBLE_EQ(weightAt(g, first->source(), first->target()), 42.0);
    EXPECT_DOUBLE_EQ(weightAt(g, second->source(), second->target()), w_second);
}

TYPED_TEST(EdgeRefTest, EdgesOfAGraphArePlainValues) {
    auto g = makeGraph<TypeParam>();
    auto edges = g.edges();
    ASSERT_EQ(edges.size(), 3u);
    for (auto& e : edges) {
        EXPECT_TRUE(e.isDetached());
        e = 99.0;
    }
    EXPECT_DOUBLE_EQ(weightAt(g, 0, 1), 2.0);   // the graph did not change
}

TYPED_TEST(EdgeRefTest, EdgesCanBeIteratedByThresholdAndStillWriteThrough) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges(2.5);   // skips the edge of weight 2
    int seen = 0;
    while (auto e = gen.next()) {
        EXPECT_GT(e->weight(), 2.5);
        *e = 1.0;
        ++seen;
    }
    EXPECT_EQ(seen, 2);
    EXPECT_DOUBLE_EQ(weightAt(g, 0, 1), 2.0);
    EXPECT_DOUBLE_EQ(weightAt(g, 1, 2), 1.0);
    EXPECT_DOUBLE_EQ(weightAt(g, 2, 3), 1.0);
}
