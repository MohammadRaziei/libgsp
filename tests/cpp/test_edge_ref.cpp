// tests/cpp/test_edge_ref.cpp
//
// Contract of gsp::Edge (a plain value) and gsp::EdgeRef (the write-through edge of a graph).

#include "conftest.hpp"
#include <Eigen/Dense>

#include <type_traits>
#include <vector>

#include "libgsp/Graph.h"

static_assert(std::is_base_of_v<gsp::Edge, gsp::EdgeRef>);
static_assert(std::has_virtual_destructor_v<gsp::Edge>);
static_assert(std::is_copy_constructible_v<gsp::Edge>);
// An Edge is a value and can be assigned (std::sort); a handle cannot. Through `Edge&` a handle detaches.
static_assert(std::is_copy_assignable_v<gsp::Edge>);
static_assert(!std::is_copy_assignable_v<gsp::EdgeRef>);
// The edge handed out by a non-const generator is an EdgeRef, by a const generator a plain Edge.
static_assert(std::is_same_v<decltype(std::declval<gsp::EdgeGenerator&>().next()), std::optional<gsp::EdgeRef>>);
static_assert(std::is_same_v<decltype(std::declval<gsp::ConstEdgeGenerator&>().next()), std::optional<gsp::Edge>>);

namespace {

// Code written against the base class, called with an EdgeRef.
void bump(gsp::Edge& e) { e += 1.0; }

template <class G>
G makeGraph() {
    G g(4);
    g.setDirected(false);
    g.setEdges({gsp::Edge(0, 1, 2.0), gsp::Edge(1, 2, 3.0), gsp::Edge(2, 3, 4.0)}, false);
    return g;
}

template <class G>
double weightAt(const G& g, uint32_t i, uint32_t j) { return Eigen::MatrixXd(g.weights())(i, j); }

} // namespace

UTEST(EdgeValue, IsAPlainValueUnrelatedToAnyGraph) {
    gsp::Edge e(1, 2, 3.0);
    EXPECT_TRUE(e.isDetached());
    e = 4.0;
    e += 1.0;
    e *= 2.0;
    EXPECT_NEAR(e.weight(), 10.0, ulps(10.0));
    EXPECT_EQ(e.source(), 1u);
    EXPECT_EQ(e.target(), 2u);

    const gsp::Edge copy = e;   // copyable
    EXPECT_NEAR(copy.weight(), 10.0, ulps(10.0));

    std::vector<gsp::Edge> v;
    v.emplace_back(0, 1, 1.0);
    v.push_back(e);
    EXPECT_EQ(v.size(), 2u);
}

template <class TypeParam>
static void EdgeRefTest_NonConstGeneratorHandsOutWriteThroughHandles(int* utest_result) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    EXPECT_FALSE(e->isDetached());

    const double before = e->weight();
    *e = before + 10.0;
    EXPECT_NEAR(weightAt(g, e->source(), e->target()), before + 10.0, ulps(before + 10.0));
}
UTEST(EdgeRefTest, NonConstGeneratorHandsOutWriteThroughHandles_SparseGraph) { EdgeRefTest_NonConstGeneratorHandsOutWriteThroughHandles<gsp::SparseGraph>(utest_result); }
UTEST(EdgeRefTest, NonConstGeneratorHandsOutWriteThroughHandles_DenseGraph) { EdgeRefTest_NonConstGeneratorHandsOutWriteThroughHandles<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void EdgeRefTest_WritingThroughABaseReferenceReachesTheGraph(int* utest_result) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    const double before = weightAt(g, e->source(), e->target());

    bump(*e);   // an Edge& that really is an EdgeRef: setWeight is virtual

    EXPECT_NEAR(weightAt(g, e->source(), e->target()), before + 1.0, ulps(before + 1.0));
    EXPECT_NEAR(e->weight(), before + 1.0, ulps(before + 1.0));
}
UTEST(EdgeRefTest, WritingThroughABaseReferenceReachesTheGraph_SparseGraph) { EdgeRefTest_WritingThroughABaseReferenceReachesTheGraph<gsp::SparseGraph>(utest_result); }
UTEST(EdgeRefTest, WritingThroughABaseReferenceReachesTheGraph_DenseGraph) { EdgeRefTest_WritingThroughABaseReferenceReachesTheGraph<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void EdgeRefTest_ConstGeneratorHandsOutDetachedValues(int* utest_result) {
    auto g = makeGraph<TypeParam>();
    auto gen = static_cast<const TypeParam&>(g).iterEdges();
    auto e = gen.next();
    ASSERT_TRUE(e.has_value());
    EXPECT_TRUE(e->isDetached());

    const double before = weightAt(g, e->source(), e->target());
    *e = before + 10.0;   // changes only the local value
    EXPECT_NEAR(weightAt(g, e->source(), e->target()), before, ulps(before));
}
UTEST(EdgeRefTest, ConstGeneratorHandsOutDetachedValues_SparseGraph) { EdgeRefTest_ConstGeneratorHandsOutDetachedValues<gsp::SparseGraph>(utest_result); }
UTEST(EdgeRefTest, ConstGeneratorHandsOutDetachedValues_DenseGraph) { EdgeRefTest_ConstGeneratorHandsOutDetachedValues<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void EdgeRefTest_CopyingAnEdgeRefGivesADetachedSnapshot(int* utest_result) {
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
    EXPECT_NEAR(weightAt(g, e->source(), e->target()), before, ulps(before));
    EXPECT_NEAR(e->weight(), before, ulps(before));
}
UTEST(EdgeRefTest, CopyingAnEdgeRefGivesADetachedSnapshot_SparseGraph) { EdgeRefTest_CopyingAnEdgeRefGivesADetachedSnapshot<gsp::SparseGraph>(utest_result); }
UTEST(EdgeRefTest, CopyingAnEdgeRefGivesADetachedSnapshot_DenseGraph) { EdgeRefTest_CopyingAnEdgeRefGivesADetachedSnapshot<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void EdgeRefTest_EachHandleKeepsItsOwnEdgeWhenTheGeneratorMovesOn(int* utest_result) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges();
    auto first = gen.next();
    auto second = gen.next();
    ASSERT_TRUE(first.has_value() && second.has_value());
    const double w_second = weightAt(g, second->source(), second->target());

    *first = 42.0;   // written after the generator already moved on

    EXPECT_NEAR(weightAt(g, first->source(), first->target()), 42.0, ulps(42.0));
    EXPECT_NEAR(weightAt(g, second->source(), second->target()), w_second, ulps(w_second));
}
UTEST(EdgeRefTest, EachHandleKeepsItsOwnEdgeWhenTheGeneratorMovesOn_SparseGraph) { EdgeRefTest_EachHandleKeepsItsOwnEdgeWhenTheGeneratorMovesOn<gsp::SparseGraph>(utest_result); }
UTEST(EdgeRefTest, EachHandleKeepsItsOwnEdgeWhenTheGeneratorMovesOn_DenseGraph) { EdgeRefTest_EachHandleKeepsItsOwnEdgeWhenTheGeneratorMovesOn<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void EdgeRefTest_EdgesOfAGraphArePlainValues(int* utest_result) {
    auto g = makeGraph<TypeParam>();
    auto edges = g.edges();
    ASSERT_EQ(edges.size(), 3u);
    for (auto& e : edges) {
        EXPECT_TRUE(e.isDetached());
        e = 99.0;
    }
    EXPECT_NEAR(weightAt(g, 0, 1), 2.0, ulps(2.0));   // the graph did not change
}
UTEST(EdgeRefTest, EdgesOfAGraphArePlainValues_SparseGraph) { EdgeRefTest_EdgesOfAGraphArePlainValues<gsp::SparseGraph>(utest_result); }
UTEST(EdgeRefTest, EdgesOfAGraphArePlainValues_DenseGraph) { EdgeRefTest_EdgesOfAGraphArePlainValues<gsp::DenseGraph>(utest_result); }

template <class TypeParam>
static void EdgeRefTest_EdgesCanBeIteratedByThresholdAndStillWriteThrough(int* utest_result) {
    auto g = makeGraph<TypeParam>();
    auto gen = g.iterEdges(2.5);   // skips the edge of weight 2
    int seen = 0;
    while (auto e = gen.next()) {
        EXPECT_GT(e->weight(), 2.5);
        *e = 1.0;
        ++seen;
    }
    EXPECT_EQ(seen, 2);
    EXPECT_NEAR(weightAt(g, 0, 1), 2.0, ulps(2.0));
    EXPECT_NEAR(weightAt(g, 1, 2), 1.0, ulps(1.0));
    EXPECT_NEAR(weightAt(g, 2, 3), 1.0, ulps(1.0));
}
UTEST(EdgeRefTest, EdgesCanBeIteratedByThresholdAndStillWriteThrough_SparseGraph) { EdgeRefTest_EdgesCanBeIteratedByThresholdAndStillWriteThrough<gsp::SparseGraph>(utest_result); }
UTEST(EdgeRefTest, EdgesCanBeIteratedByThresholdAndStillWriteThrough_DenseGraph) { EdgeRefTest_EdgesCanBeIteratedByThresholdAndStillWriteThrough<gsp::DenseGraph>(utest_result); }
