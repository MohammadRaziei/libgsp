//
// Created by Mohammad on 1/3/2026.
//

#include "conftest.hpp"
#include <vector>

#include "libgsp/VertexGraph.h"

struct VertexIteratorTest_State {
    std::unique_ptr<gsp::VertexGraph> graph;

    VertexIteratorTest_State() {
        graph = std::make_unique<gsp::VertexGraph>(5);

        // Set coordinates and names for the nodes
        graph->setCoord(0, gsp::Coord(0.0, 0.0, 0.0));
        graph->setCoord(1, gsp::Coord(1.0, 1.0, 1.0));
        graph->setCoord(2, gsp::Coord(2.0, 2.0, 2.0));
        graph->setCoord(3, gsp::Coord(3.0, 3.0, 3.0));
        graph->setCoord(4, gsp::Coord(4.0, 4.0, 4.0));

        std::vector<std::string> names = {"node0", "node1", "node2", "node3", "node4"};
        graph->setNames(names);
    }
};

struct VertexIteratorTest {
    VertexIteratorTest_State* state;
};

UTEST_F_SETUP(VertexIteratorTest) { utest_fixture->state = new VertexIteratorTest_State(); }
UTEST_F_TEARDOWN(VertexIteratorTest) { delete utest_fixture->state; }

UTEST_F(VertexIteratorTest, NonConstBeginEnd) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    // Test non-const begin/end
    auto begin_it = f.graph->begin();
    auto end_it = f.graph->end();

    ASSERT_NE(begin_it, end_it);  // Should not be equal initially

    // Test dereference operator
    EXPECT_EQ(begin_it->id, 0);
    EXPECT_EQ(begin_it->name, "node0");
    EXPECT_NEAR(begin_it->coord.x(), 0.0, ulps(0.0));
    EXPECT_NEAR(begin_it->coord.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(begin_it->coord.z(), 0.0, ulps(0.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 1);
    EXPECT_EQ(begin_it->name, "node1");
    EXPECT_NEAR(begin_it->coord.x(), 1.0, ulps(1.0));
    EXPECT_NEAR(begin_it->coord.y(), 1.0, ulps(1.0));
    EXPECT_NEAR(begin_it->coord.z(), 1.0, ulps(1.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 2);
    EXPECT_EQ(begin_it->name, "node2");
    EXPECT_NEAR(begin_it->coord.x(), 2.0, ulps(2.0));
    EXPECT_NEAR(begin_it->coord.y(), 2.0, ulps(2.0));
    EXPECT_NEAR(begin_it->coord.z(), 2.0, ulps(2.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 3);
    EXPECT_EQ(begin_it->name, "node3");
    EXPECT_NEAR(begin_it->coord.x(), 3.0, ulps(3.0));
    EXPECT_NEAR(begin_it->coord.y(), 3.0, ulps(3.0));
    EXPECT_NEAR(begin_it->coord.z(), 3.0, ulps(3.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 4);
    EXPECT_EQ(begin_it->name, "node4");
    EXPECT_NEAR(begin_it->coord.x(), 4.0, ulps(4.0));
    EXPECT_NEAR(begin_it->coord.y(), 4.0, ulps(4.0));
    EXPECT_NEAR(begin_it->coord.z(), 4.0, ulps(4.0));

    // Test increment to end
    ++begin_it;
    EXPECT_EQ(begin_it, end_it);  // Should now be at end
}

UTEST_F(VertexIteratorTest, ConstBeginEnd) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    const gsp::VertexGraph& const_graph = *f.graph;

    // Test const begin/end
    auto begin_it = const_graph.begin();
    auto end_it = const_graph.end();

    ASSERT_NE(begin_it, end_it);  // Should not be equal initially

    // Test dereference operator
    EXPECT_EQ(begin_it->id, 0);
    EXPECT_EQ(begin_it->name, "node0");
    EXPECT_NEAR(begin_it->coord.x(), 0.0, ulps(0.0));
    EXPECT_NEAR(begin_it->coord.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(begin_it->coord.z(), 0.0, ulps(0.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 1);
    EXPECT_EQ(begin_it->name, "node1");
    EXPECT_NEAR(begin_it->coord.x(), 1.0, ulps(1.0));
    EXPECT_NEAR(begin_it->coord.y(), 1.0, ulps(1.0));
    EXPECT_NEAR(begin_it->coord.z(), 1.0, ulps(1.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 2);
    EXPECT_EQ(begin_it->name, "node2");
    EXPECT_NEAR(begin_it->coord.x(), 2.0, ulps(2.0));
    EXPECT_NEAR(begin_it->coord.y(), 2.0, ulps(2.0));
    EXPECT_NEAR(begin_it->coord.z(), 2.0, ulps(2.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 3);
    EXPECT_EQ(begin_it->name, "node3");
    EXPECT_NEAR(begin_it->coord.x(), 3.0, ulps(3.0));
    EXPECT_NEAR(begin_it->coord.y(), 3.0, ulps(3.0));
    EXPECT_NEAR(begin_it->coord.z(), 3.0, ulps(3.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 4);
    EXPECT_EQ(begin_it->name, "node4");
    EXPECT_NEAR(begin_it->coord.x(), 4.0, ulps(4.0));
    EXPECT_NEAR(begin_it->coord.y(), 4.0, ulps(4.0));
    EXPECT_NEAR(begin_it->coord.z(), 4.0, ulps(4.0));

    // Test increment to end
    ++begin_it;
    EXPECT_EQ(begin_it, end_it);  // Should now be at end
}

UTEST_F(VertexIteratorTest, CBeginCEnd) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    const gsp::VertexGraph& const_graph = *f.graph;

    // Test cbegin/cend
    auto begin_it = const_graph.cbegin();
    auto end_it = const_graph.cend();

    ASSERT_NE(begin_it, end_it);  // Should not be equal initially

    // Test dereference operator
    EXPECT_EQ(begin_it->id, 0);
    EXPECT_EQ(begin_it->name, "node0");
    EXPECT_NEAR(begin_it->coord.x(), 0.0, ulps(0.0));
    EXPECT_NEAR(begin_it->coord.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(begin_it->coord.z(), 0.0, ulps(0.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 1);
    EXPECT_EQ(begin_it->name, "node1");
    EXPECT_NEAR(begin_it->coord.x(), 1.0, ulps(1.0));
    EXPECT_NEAR(begin_it->coord.y(), 1.0, ulps(1.0));
    EXPECT_NEAR(begin_it->coord.z(), 1.0, ulps(1.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 2);
    EXPECT_EQ(begin_it->name, "node2");
    EXPECT_NEAR(begin_it->coord.x(), 2.0, ulps(2.0));
    EXPECT_NEAR(begin_it->coord.y(), 2.0, ulps(2.0));
    EXPECT_NEAR(begin_it->coord.z(), 2.0, ulps(2.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 3);
    EXPECT_EQ(begin_it->name, "node3");
    EXPECT_NEAR(begin_it->coord.x(), 3.0, ulps(3.0));
    EXPECT_NEAR(begin_it->coord.y(), 3.0, ulps(3.0));
    EXPECT_NEAR(begin_it->coord.z(), 3.0, ulps(3.0));

    // Test increment
    ++begin_it;
    ASSERT_NE(begin_it, end_it);  // Should not be at end yet
    EXPECT_EQ(begin_it->id, 4);
    EXPECT_EQ(begin_it->name, "node4");
    EXPECT_NEAR(begin_it->coord.x(), 4.0, ulps(4.0));
    EXPECT_NEAR(begin_it->coord.y(), 4.0, ulps(4.0));
    EXPECT_NEAR(begin_it->coord.z(), 4.0, ulps(4.0));

    // Test increment to end
    ++begin_it;
    EXPECT_EQ(begin_it, end_it);  // Should now be at end
}

UTEST_F(VertexIteratorTest, IteratorEquality) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin();
    
    EXPECT_EQ(it1, it2);  // Two iterators at same position should be equal
    
    ++it1;
    EXPECT_NE(it1, it2);  // Different positions should not be equal
    
    ++it2;
    EXPECT_EQ(it1, it2);  // Same position again should be equal
}

UTEST_F(VertexIteratorTest, IteratorDereference) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();
    
    // Test operator*
    const auto& node_ref = *it;
    EXPECT_EQ(node_ref.id, 0);
    EXPECT_EQ(node_ref.name, "node0");
    EXPECT_NEAR(node_ref.coord.x(), 0.0, ulps(0.0));
    EXPECT_NEAR(node_ref.coord.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(node_ref.coord.z(), 0.0, ulps(0.0));
    
    // Test operator->
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
    EXPECT_NEAR(it->coord.x(), 0.0, ulps(0.0));
    EXPECT_NEAR(it->coord.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(it->coord.z(), 0.0, ulps(0.0));
}

UTEST_F(VertexIteratorTest, RangeBasedForLoop) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    std::vector<gsp::Node> nodes;

    // Test range-based for with non-const
    for (const auto& node : *f.graph) {
        nodes.push_back(node);
    }

    EXPECT_EQ(nodes.size(), 5);
    EXPECT_EQ(nodes[0].id, 0);
    EXPECT_EQ(nodes[0].name, "node0");
    EXPECT_NEAR(nodes[0].coord.x(), 0.0, ulps(0.0));
    EXPECT_NEAR(nodes[0].coord.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(nodes[0].coord.z(), 0.0, ulps(0.0));

    EXPECT_EQ(nodes[1].id, 1);
    EXPECT_EQ(nodes[1].name, "node1");
    EXPECT_NEAR(nodes[1].coord.x(), 1.0, ulps(1.0));
    EXPECT_NEAR(nodes[1].coord.y(), 1.0, ulps(1.0));
    EXPECT_NEAR(nodes[1].coord.z(), 1.0, ulps(1.0));

    EXPECT_EQ(nodes[2].id, 2);
    EXPECT_EQ(nodes[2].name, "node2");
    EXPECT_NEAR(nodes[2].coord.x(), 2.0, ulps(2.0));
    EXPECT_NEAR(nodes[2].coord.y(), 2.0, ulps(2.0));
    EXPECT_NEAR(nodes[2].coord.z(), 2.0, ulps(2.0));

    EXPECT_EQ(nodes[3].id, 3);
    EXPECT_EQ(nodes[3].name, "node3");
    EXPECT_NEAR(nodes[3].coord.x(), 3.0, ulps(3.0));
    EXPECT_NEAR(nodes[3].coord.y(), 3.0, ulps(3.0));
    EXPECT_NEAR(nodes[3].coord.z(), 3.0, ulps(3.0));

    EXPECT_EQ(nodes[4].id, 4);
    EXPECT_EQ(nodes[4].name, "node4");
    EXPECT_NEAR(nodes[4].coord.x(), 4.0, ulps(4.0));
    EXPECT_NEAR(nodes[4].coord.y(), 4.0, ulps(4.0));
    EXPECT_NEAR(nodes[4].coord.z(), 4.0, ulps(4.0));
}

UTEST_F(VertexIteratorTest, ConstRangeBasedForLoop) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    std::vector<gsp::Node> nodes;
    const gsp::VertexGraph& const_graph = *f.graph;

    // Test range-based for with const
    for (const auto& node : const_graph) {
        nodes.push_back(node);
    }

    EXPECT_EQ(nodes.size(), 5);
    EXPECT_EQ(nodes[0].id, 0);
    EXPECT_EQ(nodes[0].name, "node0");
    EXPECT_NEAR(nodes[0].coord.x(), 0.0, ulps(0.0));
    EXPECT_NEAR(nodes[0].coord.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(nodes[0].coord.z(), 0.0, ulps(0.0));

    EXPECT_EQ(nodes[1].id, 1);
    EXPECT_EQ(nodes[1].name, "node1");
    EXPECT_NEAR(nodes[1].coord.x(), 1.0, ulps(1.0));
    EXPECT_NEAR(nodes[1].coord.y(), 1.0, ulps(1.0));
    EXPECT_NEAR(nodes[1].coord.z(), 1.0, ulps(1.0));

    EXPECT_EQ(nodes[2].id, 2);
    EXPECT_EQ(nodes[2].name, "node2");
    EXPECT_NEAR(nodes[2].coord.x(), 2.0, ulps(2.0));
    EXPECT_NEAR(nodes[2].coord.y(), 2.0, ulps(2.0));
    EXPECT_NEAR(nodes[2].coord.z(), 2.0, ulps(2.0));

    EXPECT_EQ(nodes[3].id, 3);
    EXPECT_EQ(nodes[3].name, "node3");
    EXPECT_NEAR(nodes[3].coord.x(), 3.0, ulps(3.0));
    EXPECT_NEAR(nodes[3].coord.y(), 3.0, ulps(3.0));
    EXPECT_NEAR(nodes[3].coord.z(), 3.0, ulps(3.0));

    EXPECT_EQ(nodes[4].id, 4);
    EXPECT_EQ(nodes[4].name, "node4");
    EXPECT_NEAR(nodes[4].coord.x(), 4.0, ulps(4.0));
    EXPECT_NEAR(nodes[4].coord.y(), 4.0, ulps(4.0));
    EXPECT_NEAR(nodes[4].coord.z(), 4.0, ulps(4.0));
}

UTEST_F(VertexIteratorTest, IteratorDecrement) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();
    
    // Move to the second element
    ++it;
    EXPECT_EQ(it->id, 1);
    
    // Move back to the first element
    --it;
    EXPECT_EQ(it->id, 0);
    
    // Test post-decrement
    auto temp_it = it--;
    EXPECT_EQ(temp_it->id, 0);
    // Since we're at position 0, decrementing should not change the iterator
    // (behavior depends on implementation, but we should not crash)
}

UTEST_F(VertexIteratorTest, IteratorComparison) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin();
    ++it2;  // it2 is now at position 1
    
    EXPECT_NE(it1, it2);
    EXPECT_FALSE(it1 == it2);
    EXPECT_TRUE(it1 != it2);
    
    ++it1;  // Now both are at position 1
    EXPECT_EQ(it1, it2);
    EXPECT_TRUE(it1 == it2);
    EXPECT_FALSE(it1 != it2);
}

UTEST_F(VertexIteratorTest, EmptyGraph) {
    auto empty_graph = std::make_unique<gsp::VertexGraph>(0);
    
    auto begin_it = empty_graph->begin();
    auto end_it = empty_graph->end();
    
    EXPECT_EQ(begin_it, end_it);  // For empty graph, begin should equal end
}

UTEST_F(VertexIteratorTest, SingleElementGraph) {
    auto single_graph = std::make_unique<gsp::VertexGraph>(1);
    single_graph->setCoord(0, gsp::Coord(5.0, 5.0, 5.0));
    std::vector<std::string> names = {"single"};
    single_graph->setNames(names);
    
    auto begin_it = single_graph->begin();
    auto end_it = single_graph->end();
    
    ASSERT_NE(begin_it, end_it);  // Should not be equal initially
    
    EXPECT_EQ(begin_it->id, 0);
    EXPECT_EQ(begin_it->name, "single");
    EXPECT_NEAR(begin_it->coord.x(), 5.0, ulps(5.0));
    EXPECT_NEAR(begin_it->coord.y(), 5.0, ulps(5.0));
    EXPECT_NEAR(begin_it->coord.z(), 5.0, ulps(5.0));

    ++begin_it;
    EXPECT_EQ(begin_it, end_it);  // Should now be at end
}

// Additional tests for enhanced iterator functionality
UTEST_F(VertexIteratorTest, EnhancedIteratorArithmeticPlusEquals) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();

    // Test += operator
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");

    it += 1;
    EXPECT_EQ(it->id, 1);
    EXPECT_EQ(it->name, "node1");

    it += 1;
    EXPECT_EQ(it->id, 2);
    EXPECT_EQ(it->name, "node2");
}

UTEST_F(VertexIteratorTest, EnhancedIteratorArithmeticMinusEquals) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin() + 2;

    // Test -= operator
    EXPECT_EQ(it->id, 2);
    EXPECT_EQ(it->name, "node2");

    it -= 1;
    EXPECT_EQ(it->id, 1);
    EXPECT_EQ(it->name, "node1");

    it -= 1;
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
}

UTEST_F(VertexIteratorTest, EnhancedIteratorArithmeticPlusOperator) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();

    // Test + operator
    auto it_plus_2 = it + 2;
    EXPECT_EQ(it_plus_2->id, 2);
    EXPECT_EQ(it_plus_2->name, "node2");

    auto it_plus_1 = it + 1;
    EXPECT_EQ(it_plus_1->id, 1);
    EXPECT_EQ(it_plus_1->name, "node1");

    // Original iterator should not be modified
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
}

UTEST_F(VertexIteratorTest, EnhancedIteratorArithmeticMinusOperator) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin() + 2;

    // Test - operator
    auto it_minus_1 = it - 1;
    EXPECT_EQ(it_minus_1->id, 1);
    EXPECT_EQ(it_minus_1->name, "node1");

    auto it_minus_2 = it - 2;
    EXPECT_EQ(it_minus_2->id, 0);
    EXPECT_EQ(it_minus_2->name, "node0");

    // Original iterator should not be modified
    EXPECT_EQ(it->id, 2);
    EXPECT_EQ(it->name, "node2");
}

UTEST_F(VertexIteratorTest, EnhancedIteratorSubtraction) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 2;

    // Test subtraction between iterators
    auto distance = it2 - it1;
    EXPECT_EQ(distance, 2);

    auto distance2 = it1 - it2;
    EXPECT_EQ(distance2, -2);

    // Same iterator should have distance 0
    auto distance3 = it1 - it1;
    EXPECT_EQ(distance3, 0);
}

UTEST_F(VertexIteratorTest, EnhancedIteratorSubscriptOperator) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();

    // Test subscript operator
    EXPECT_EQ(it[0].id, 0);
    EXPECT_EQ(it[0].name, "node0");

    EXPECT_EQ(it[1].id, 1);
    EXPECT_EQ(it[1].name, "node1");

    EXPECT_EQ(it[2].id, 2);
    EXPECT_EQ(it[2].name, "node2");

    // Original iterator should not be modified
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
}

UTEST_F(VertexIteratorTest, EnhancedIteratorSubscriptOperatorConst) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    const gsp::VertexGraph& const_graph = *f.graph;
    auto it = const_graph.begin();

    // Test subscript operator with const iterator
    EXPECT_EQ(it[0].id, 0);
    EXPECT_EQ(it[0].name, "node0");

    EXPECT_EQ(it[3].id, 3);
    EXPECT_EQ(it[3].name, "node3");
}

UTEST_F(VertexIteratorTest, EnhancedIteratorLessThanComparison) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 1;
    auto it3 = f.graph->begin() + 2;

    // Test < operator
    EXPECT_TRUE(it1 < it2);
    EXPECT_TRUE(it2 < it3);
    EXPECT_TRUE(it1 < it3);

    EXPECT_FALSE(it2 < it1);
    EXPECT_FALSE(it3 < it2);
    EXPECT_FALSE(it3 < it1);

    // Self comparison should be false
    EXPECT_FALSE(it1 < it1);
}

UTEST_F(VertexIteratorTest, EnhancedIteratorLessThanOrEqualComparison) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 2;

    // Test <= operator
    EXPECT_TRUE(it1 <= it2);
    EXPECT_TRUE(it1 <= it1);  // Self comparison
    EXPECT_FALSE(it2 <= it1);

    auto it3 = f.graph->begin() + 2;
    EXPECT_TRUE(it2 <= it3);  // Equal iterators
}

UTEST_F(VertexIteratorTest, EnhancedIteratorGreaterThanComparison) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 1;
    auto it3 = f.graph->begin() + 2;

    // Test > operator
    EXPECT_TRUE(it2 > it1);
    EXPECT_TRUE(it3 > it2);
    EXPECT_TRUE(it3 > it1);

    EXPECT_FALSE(it1 > it2);
    EXPECT_FALSE(it2 > it3);
    EXPECT_FALSE(it1 > it3);

    // Self comparison should be false
    EXPECT_FALSE(it1 > it1);
}

UTEST_F(VertexIteratorTest, EnhancedIteratorGreaterThanOrEqualComparison) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 2;

    // Test >= operator
    EXPECT_TRUE(it2 >= it1);
    EXPECT_TRUE(it1 >= it1);  // Self comparison
    EXPECT_FALSE(it1 >= it2);

    auto it3 = f.graph->begin() + 2;
    EXPECT_TRUE(it2 >= it3);  // Equal iterators
}

UTEST_F(VertexIteratorTest, EnhancedIteratorRandomAccessIteration) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    // Test random access iteration
    std::vector<gsp::Node> nodes;
    for (int i = 0; i < 3; ++i) {  // Use smaller range for our test graph
        auto it = f.graph->begin() + i;
        nodes.push_back(*it);
    }

    EXPECT_EQ(nodes.size(), 3);
    EXPECT_EQ(nodes[0].id, 0);
    EXPECT_EQ(nodes[0].name, "node0");
    EXPECT_EQ(nodes[1].id, 1);
    EXPECT_EQ(nodes[1].name, "node1");
    EXPECT_EQ(nodes[2].id, 2);
    EXPECT_EQ(nodes[2].name, "node2");
}

UTEST_F(VertexIteratorTest, EnhancedIteratorConstIteratorArithmetic) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    const gsp::VertexGraph& const_graph = *f.graph;
    auto it = const_graph.begin();

    // Test arithmetic operations with const iterator
    auto it_plus_2 = it + 2;
    EXPECT_EQ(it_plus_2->id, 2);
    EXPECT_EQ(it_plus_2->name, "node2");

    auto it_plus_1 = it_plus_2 - 1;
    EXPECT_EQ(it_plus_1->id, 1);
    EXPECT_EQ(it_plus_1->name, "node1");

    EXPECT_EQ((it_plus_2 - it), 2);
    EXPECT_TRUE(it < it_plus_2);
    EXPECT_TRUE(it_plus_2 > it);
}

UTEST_F(VertexIteratorTest, EnhancedIteratorDistanceCalculation) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto begin_it = f.graph->begin();
    auto end_it = f.graph->end();

    // Calculate total distance
    auto total_distance = end_it - begin_it;
    EXPECT_EQ(total_distance, 5);  // Our test graph has 5 nodes

    // Test partial distances
    auto mid_it = begin_it + 2;
    EXPECT_EQ((mid_it - begin_it), 2);
    EXPECT_EQ((end_it - mid_it), 3);
}

UTEST_F(VertexIteratorTest, EnhancedIteratorOutOfRangeSubscript) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();

    // Test that out of range access throws exception
    EXPECT_EXCEPTION(it[10], std::out_of_range);
    EXPECT_EXCEPTION((it + 5)[0], std::out_of_range);
    EXPECT_EXCEPTION((it - 1)[0], std::out_of_range);
}

UTEST_F(VertexIteratorTest, EnhancedIteratorBidirectionalCompatibility) {
    VertexIteratorTest_State& f = *utest_fixture->state;
    // Ensure backward compatibility with bidirectional operations
    auto it = f.graph->begin();

    // Test increment
    ++it;
    EXPECT_EQ(it->id, 1);
    EXPECT_EQ(it->name, "node1");

    // Test decrement
    --it;
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");

    // Test post-increment
    auto old_it = it++;
    EXPECT_EQ(old_it->id, 0);
    EXPECT_EQ(it->id, 1);

    // Test post-decrement
    auto old_it2 = it--;
    EXPECT_EQ(old_it2->id, 1);
    EXPECT_EQ(it->id, 0);
}

struct EnhancedIteratorTest_State {
    std::unique_ptr<gsp::VertexGraph> graph;

    EnhancedIteratorTest_State() {
        graph = std::make_unique<gsp::VertexGraph>(5);
        
        // Set coordinates and names for the nodes
        graph->setCoord(0, gsp::Coord(0.0, 0.0, 0.0));
        graph->setCoord(1, gsp::Coord(1.0, 1.0, 1.0));
        graph->setCoord(2, gsp::Coord(2.0, 2.0, 2.0));
        graph->setCoord(3, gsp::Coord(3.0, 3.0, 3.0));
        graph->setCoord(4, gsp::Coord(4.0, 4.0, 4.0));
        
        std::vector<std::string> names = {"node0", "node1", "node2", "node3", "node4"};
        graph->setNames(names);
    }
};

struct EnhancedIteratorTest {
    EnhancedIteratorTest_State* state;
};

UTEST_F_SETUP(EnhancedIteratorTest) { utest_fixture->state = new EnhancedIteratorTest_State(); }
UTEST_F_TEARDOWN(EnhancedIteratorTest) { delete utest_fixture->state; }

UTEST_F(EnhancedIteratorTest, ArithmeticPlusEquals) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();
    
    // Test += operator
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
    
    it += 2;
    EXPECT_EQ(it->id, 2);
    EXPECT_EQ(it->name, "node2");
    
    it += 1;
    EXPECT_EQ(it->id, 3);
    EXPECT_EQ(it->name, "node3");
}

UTEST_F(EnhancedIteratorTest, ArithmeticMinusEquals) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin() + 3;
    
    // Test -= operator
    EXPECT_EQ(it->id, 3);
    EXPECT_EQ(it->name, "node3");
    
    it -= 1;
    EXPECT_EQ(it->id, 2);
    EXPECT_EQ(it->name, "node2");
    
    it -= 2;
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
}

UTEST_F(EnhancedIteratorTest, ArithmeticPlusOperator) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();
    
    // Test + operator
    auto it_plus_2 = it + 2;
    EXPECT_EQ(it_plus_2->id, 2);
    EXPECT_EQ(it_plus_2->name, "node2");
    
    auto it_plus_4 = it + 4;
    EXPECT_EQ(it_plus_4->id, 4);
    EXPECT_EQ(it_plus_4->name, "node4");
    
    // Original iterator should not be modified
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
}

UTEST_F(EnhancedIteratorTest, ArithmeticMinusOperator) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin() + 4;
    
    // Test - operator
    auto it_minus_2 = it - 2;
    EXPECT_EQ(it_minus_2->id, 2);
    EXPECT_EQ(it_minus_2->name, "node2");
    
    auto it_minus_4 = it - 4;
    EXPECT_EQ(it_minus_4->id, 0);
    EXPECT_EQ(it_minus_4->name, "node0");
    
    // Original iterator should not be modified
    EXPECT_EQ(it->id, 4);
    EXPECT_EQ(it->name, "node4");
}

UTEST_F(EnhancedIteratorTest, IteratorSubtraction) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 3;
    
    // Test subtraction between iterators
    auto distance = it2 - it1;
    EXPECT_EQ(distance, 3);
    
    auto distance2 = it1 - it2;
    EXPECT_EQ(distance2, -3);
    
    // Same iterator should have distance 0
    auto distance3 = it1 - it1;
    EXPECT_EQ(distance3, 0);
}

UTEST_F(EnhancedIteratorTest, SubscriptOperator) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();
    
    // Test subscript operator
    EXPECT_EQ(it[0].id, 0);
    EXPECT_EQ(it[0].name, "node0");
    
    EXPECT_EQ(it[1].id, 1);
    EXPECT_EQ(it[1].name, "node1");
    
    EXPECT_EQ(it[2].id, 2);
    EXPECT_EQ(it[2].name, "node2");
    
    EXPECT_EQ(it[4].id, 4);
    EXPECT_EQ(it[4].name, "node4");
    
    // Original iterator should not be modified
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
}

UTEST_F(EnhancedIteratorTest, SubscriptOperatorConst) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    const gsp::VertexGraph& const_graph = *f.graph;
    auto it = const_graph.begin();
    
    // Test subscript operator with const iterator
    EXPECT_EQ(it[0].id, 0);
    EXPECT_EQ(it[0].name, "node0");
    
    EXPECT_EQ(it[3].id, 3);
    EXPECT_EQ(it[3].name, "node3");
}

UTEST_F(EnhancedIteratorTest, LessThanComparison) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 2;
    auto it3 = f.graph->begin() + 4;
    
    // Test < operator
    EXPECT_TRUE(it1 < it2);
    EXPECT_TRUE(it2 < it3);
    EXPECT_TRUE(it1 < it3);
    
    EXPECT_FALSE(it2 < it1);
    EXPECT_FALSE(it3 < it2);
    EXPECT_FALSE(it3 < it1);
    
    // Self comparison should be false
    EXPECT_FALSE(it1 < it1);
}

UTEST_F(EnhancedIteratorTest, LessThanOrEqualComparison) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 2;
    
    // Test <= operator
    EXPECT_TRUE(it1 <= it2);
    EXPECT_TRUE(it1 <= it1);  // Self comparison
    EXPECT_FALSE(it2 <= it1);
    
    auto it3 = f.graph->begin() + 2;
    EXPECT_TRUE(it2 <= it3);  // Equal iterators
}

UTEST_F(EnhancedIteratorTest, GreaterThanComparison) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 2;
    auto it3 = f.graph->begin() + 4;
    
    // Test > operator
    EXPECT_TRUE(it2 > it1);
    EXPECT_TRUE(it3 > it2);
    EXPECT_TRUE(it3 > it1);
    
    EXPECT_FALSE(it1 > it2);
    EXPECT_FALSE(it2 > it3);
    EXPECT_FALSE(it1 > it3);
    
    // Self comparison should be false
    EXPECT_FALSE(it1 > it1);
}

UTEST_F(EnhancedIteratorTest, GreaterThanOrEqualComparison) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it1 = f.graph->begin();
    auto it2 = f.graph->begin() + 2;
    
    // Test >= operator
    EXPECT_TRUE(it2 >= it1);
    EXPECT_TRUE(it1 >= it1);  // Self comparison
    EXPECT_FALSE(it1 >= it2);
    
    auto it3 = f.graph->begin() + 2;
    EXPECT_TRUE(it2 >= it3);  // Equal iterators
}

UTEST_F(EnhancedIteratorTest, RandomAccessIteration) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    // Test random access iteration
    std::vector<gsp::Node> nodes;
    for (int i = 0; i < 5; ++i) {
        auto it = f.graph->begin() + i;
        nodes.push_back(*it);
    }
    
    EXPECT_EQ(nodes.size(), 5);
    EXPECT_EQ(nodes[0].id, 0);
    EXPECT_EQ(nodes[0].name, "node0");
    EXPECT_EQ(nodes[1].id, 1);
    EXPECT_EQ(nodes[1].name, "node1");
    EXPECT_EQ(nodes[2].id, 2);
    EXPECT_EQ(nodes[2].name, "node2");
    EXPECT_EQ(nodes[3].id, 3);
    EXPECT_EQ(nodes[3].name, "node3");
    EXPECT_EQ(nodes[4].id, 4);
    EXPECT_EQ(nodes[4].name, "node4");
}

UTEST_F(EnhancedIteratorTest, ConstIteratorArithmetic) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    const gsp::VertexGraph& const_graph = *f.graph;
    auto it = const_graph.begin();
    
    // Test arithmetic operations with const iterator
    auto it_plus_3 = it + 3;
    EXPECT_EQ(it_plus_3->id, 3);
    EXPECT_EQ(it_plus_3->name, "node3");
    
    auto it_plus_1 = it_plus_3 - 2;
    EXPECT_EQ(it_plus_1->id, 1);
    EXPECT_EQ(it_plus_1->name, "node1");
    
    EXPECT_EQ((it_plus_3 - it), 3);
    EXPECT_TRUE(it < it_plus_3);
    EXPECT_TRUE(it_plus_3 > it);
}

UTEST_F(EnhancedIteratorTest, IteratorDistanceCalculation) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto begin_it = f.graph->begin();
    auto end_it = f.graph->end();
    
    // Calculate total distance
    auto total_distance = end_it - begin_it;
    EXPECT_EQ(total_distance, 5);
    
    // Test partial distances
    auto mid_it = begin_it + 3;
    EXPECT_EQ((mid_it - begin_it), 3);
    EXPECT_EQ((end_it - mid_it), 2);
}

UTEST_F(EnhancedIteratorTest, OutOfRangeSubscript) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    auto it = f.graph->begin();
    
    // Test that out of range access throws exception
    EXPECT_EXCEPTION(it[10], std::out_of_range);
    EXPECT_EXCEPTION((it + 5)[0], std::out_of_range);
    EXPECT_EXCEPTION((it - 1)[0], std::out_of_range);
}

UTEST_F(EnhancedIteratorTest, VertexIteratorSpecificFeatures) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    // Test VertexIterator-specific features
    auto it = f.graph->begin();
    
    // Test conversion to ConstVertexIterator
    gsp::ConstVertexIterator const_it = it;
    EXPECT_EQ(const_it->id, 0);
    EXPECT_EQ(const_it->name, "node0");
    
    // Test arithmetic operations
    it += 2;
    EXPECT_EQ(it->id, 2);
    EXPECT_EQ(it->name, "node2");
    
    it -= 1;
    EXPECT_EQ(it->id, 1);
    EXPECT_EQ(it->name, "node1");
    
    // Test subscript with VertexIterator
    EXPECT_EQ(it[1].id, 2);  // it is at position 1, so it[1] is position 2
    EXPECT_EQ((it + 2)->id, 3);  // it is at position 1, so it+2 is position 3
}

UTEST_F(EnhancedIteratorTest, BidirectionalCompatibility) {
    EnhancedIteratorTest_State& f = *utest_fixture->state;
    // Ensure backward compatibility with bidirectional operations
    auto it = f.graph->begin();
    
    // Test increment
    ++it;
    EXPECT_EQ(it->id, 1);
    EXPECT_EQ(it->name, "node1");
    
    // Test decrement
    --it;
    EXPECT_EQ(it->id, 0);
    EXPECT_EQ(it->name, "node0");
    
    // Test post-increment
    auto old_it = it++;
    EXPECT_EQ(old_it->id, 0);
    EXPECT_EQ(it->id, 1);
    
    // Test post-decrement
    auto old_it2 = it--;
    EXPECT_EQ(old_it2->id, 1);
    EXPECT_EQ(it->id, 0);
}

UTEST_F(EnhancedIteratorTest, EmptyGraphHandling) {
    auto empty_graph = std::make_unique<gsp::VertexGraph>(0);
    
    auto begin_it = empty_graph->begin();
    auto end_it = empty_graph->end();
    
    // For empty graph, begin should equal end
    EXPECT_EQ(begin_it, end_it);
    
    // Operations on empty graph should be safe
    EXPECT_EQ((end_it - begin_it), 0);
    
    // Attempting to access elements should throw
    EXPECT_EXCEPTION(*begin_it, std::out_of_range);
    EXPECT_EXCEPTION(begin_it[0], std::out_of_range);
}
// std::reverse_iterator used to give references into a temporary copy (seen with AddressSanitizer)
UTEST(VertexIteratorReverse, ReferencesStayValid) {
    gsp::VertexGraph g(3);
    g.setNames({"a", "b", "c"});

    std::string seen;
    for (auto it = g.rbegin(); it != g.rend(); ++it) {
        const gsp::Node& node = *it;
        seen += node.name + it->name;
    }
    EXPECT_STREQ(seen.c_str(), "ccbbaa");

    const gsp::VertexGraph& view = g;
    auto first = view.rbegin();
    EXPECT_EQ((*first).id, 2u);
    EXPECT_EQ(first[2].id, 0u);
    EXPECT_EQ(view.crend() - view.crbegin(), 3);
    EXPECT_TRUE(view.crbegin() < view.crend());
    EXPECT_TRUE(g.rbegin().base() == g.end());
    EXPECT_TRUE(g.rend().base() == g.begin());
}

// `*it` is a value: it does not change when the iterator moves, and its coordinates still write to the graph
UTEST(VertexIteratorValue, NodeOutlivesTheStepAndWritesCoords) {
    gsp::VertexGraph g(2);
    g.setNames({"a", "b"});

    auto it = g.begin();
    auto first = *it;
    const auto& same = *it;
    ++it;
    EXPECT_EQ(first.id, 0u);
    EXPECT_STREQ(same.name.c_str(), "a");

    first.coord.setX(7.0);
    EXPECT_NEAR(g.coords()(0, 0), 7.0, ulps(7.0));
}
