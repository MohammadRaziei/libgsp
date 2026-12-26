#include "conftest.hpp"
#include <memory>
#include <vector>

#include "libgsp/Graph.h"

struct GraphOperationsTest_State {
    std::unique_ptr<gsp::DenseGraph> original_dense;
    std::unique_ptr<gsp::SparseGraph> original_sparse;

    GraphOperationsTest_State() {
        // Create a test graph with some data
        original_dense = std::make_unique<gsp::DenseGraph>(3);
        original_sparse = std::make_unique<gsp::SparseGraph>(3);

        // Set coordinates and names for the original graphs
        original_dense->setCoord(0, gsp::Coord(0.0, 0.0, 0.0));
        original_dense->setCoord(1, gsp::Coord(1.0, 1.0, 1.0));
        original_dense->setCoord(2, gsp::Coord(2.0, 2.0, 2.0));

        original_sparse->setCoord(0, gsp::Coord(0.0, 0.0, 0.0));
        original_sparse->setCoord(1, gsp::Coord(1.0, 1.0, 1.0));
        original_sparse->setCoord(2, gsp::Coord(2.0, 2.0, 2.0));

        std::vector<std::string> names = {"node0", "node1", "node2"};
        original_dense->setNames(names);
        original_sparse->setNames(names);

        // Set some edges to make sure they get processed
        std::vector<gsp::Edge> edges = {{0, 1, 1.5}, {1, 2, 2.5}};
        original_dense->setEdges(edges, false); // undirected
        original_sparse->setEdges(edges, false); // undirected
    }
};

// Test move constructor
struct GraphOperationsTest {
    GraphOperationsTest_State* state;
};

UTEST_F_SETUP(GraphOperationsTest) { utest_fixture->state = new GraphOperationsTest_State(); }
UTEST_F_TEARDOWN(GraphOperationsTest) { delete utest_fixture->state; }

UTEST_F(GraphOperationsTest, MoveConstructor) {
    gsp::DenseGraph original(3);
    original.setCoord(0, gsp::Coord(0.0, 0.0, 0.0));
    original.setCoord(1, gsp::Coord(1.0, 1.0, 1.0));
    original.setCoord(2, gsp::Coord(2.0, 2.0, 2.0));

    std::vector<std::string> names = {"node0", "node1", "node2"};
    original.setNames(names);

    std::vector<gsp::Edge> edges = {{0, 1, 1.5}, {1, 2, 2.5}};
    original.setEdges(edges, false);

    // Test move constructor
    gsp::DenseGraph moved_graph = std::move(original);

    // Verify that moved_graph has the correct data
    ASSERT_EQ(moved_graph.numNodes(), 3);
    EXPECT_EQ(moved_graph.name(0), "node0");
    EXPECT_EQ(moved_graph.name(1), "node1");
    EXPECT_EQ(moved_graph.name(2), "node2");

    auto coord0 = moved_graph.coord(0);
    EXPECT_NEAR(coord0.x(), 0.0, ulps(0.0));
    EXPECT_NEAR(coord0.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(coord0.z(), 0.0, ulps(0.0));

    auto edges_moved = moved_graph.edges();
    EXPECT_EQ(edges_moved.size(), 2);
}

// Test move assignment operator
UTEST_F(GraphOperationsTest, MoveAssignmentOperator) {
    // Create source graph
    gsp::DenseGraph source(2);
    source.setCoord(0, gsp::Coord(10.0, 10.0, 10.0));
    source.setCoord(1, gsp::Coord(20.0, 20.0, 20.0));

    std::vector<std::string> source_names = {"src0", "src1"};
    source.setNames(source_names);

    std::vector<gsp::Edge> source_edges = {{0, 1, 3.0}};
    source.setEdges(source_edges, true);

    // Create destination graph with different data
    gsp::DenseGraph dest(4);
    dest.setCoord(0, gsp::Coord(100.0, 100.0, 100.0));
    dest.setCoord(1, gsp::Coord(200.0, 200.0, 200.0));
    dest.setCoord(2, gsp::Coord(300.0, 300.0, 300.0));
    dest.setCoord(3, gsp::Coord(400.0, 400.0, 400.0));

    std::vector<std::string> dest_names = {"dest0", "dest1", "dest2", "dest3"};
    dest.setNames(dest_names);

    // Verify initial state of destination
    EXPECT_EQ(dest.numNodes(), 4);
    EXPECT_EQ(dest.name(0), "dest0");

    // Perform move assignment
    dest = std::move(source);

    // Verify that dest now has source's data
    EXPECT_EQ(dest.numNodes(), 2);
    EXPECT_EQ(dest.name(0), "src0");
    EXPECT_EQ(dest.name(1), "src1");

    auto new_coord0 = dest.coord(0);
    EXPECT_NEAR(new_coord0.x(), 10.0, ulps(10.0));
    EXPECT_NEAR(new_coord0.y(), 10.0, ulps(10.0));
    EXPECT_NEAR(new_coord0.z(), 10.0, ulps(10.0));

    auto edges_moved = dest.edges();
    EXPECT_EQ(edges_moved.size(), 1);
}

// Test self move assignment (should be safe)
UTEST_F(GraphOperationsTest, SelfMoveAssignment) {
    gsp::DenseGraph graph(2);
    graph.setCoord(0, gsp::Coord(5.0, 5.0, 5.0));
    graph.setCoord(1, gsp::Coord(6.0, 6.0, 6.0));

    std::vector<std::string> names = {"test0", "test1"};
    graph.setNames(names);

    std::vector<gsp::Edge> edges = {{0, 1, 1.0}};
    graph.setEdges(edges, false);

    // Store original values
    auto original_coord0 = graph.coord(0);
    auto original_coord1 = graph.coord(1);
    std::string original_name0 = graph.name(0);
    std::string original_name1 = graph.name(1);

    // Self move assignment should be safe
    graph = std::move(graph);

    // Values should remain the same
    EXPECT_EQ(graph.numNodes(), 2);
    EXPECT_EQ(graph.name(0), original_name0);
    EXPECT_EQ(graph.name(1), original_name1);

    auto coord0_after = graph.coord(0);
    EXPECT_NEAR(coord0_after.x(), original_coord0.x(), ulps(original_coord0.x()));
    EXPECT_NEAR(coord0_after.y(), original_coord0.y(), ulps(original_coord0.y()));
    EXPECT_NEAR(coord0_after.z(), original_coord0.z(), ulps(original_coord0.z()));
}

// Test clone method (returns value)
UTEST_F(GraphOperationsTest, CloneMethod) {
    GraphOperationsTest_State& f = *utest_fixture->state;
    // Test clone on dense graph
    auto cloned_dense = f.original_dense->clone();
    
    // Verify that cloned graph has same properties
    ASSERT_EQ(cloned_dense.numNodes(), f.original_dense->numNodes());
    EXPECT_EQ(cloned_dense.name(0), f.original_dense->name(0));
    EXPECT_EQ(cloned_dense.name(1), f.original_dense->name(1));
    EXPECT_EQ(cloned_dense.name(2), f.original_dense->name(2));

    auto orig_coord0 = f.original_dense->coord(0);
    auto clone_coord0 = cloned_dense.coord(0);
    EXPECT_NEAR(orig_coord0.x(), clone_coord0.x(), ulps(clone_coord0.x()));
    EXPECT_NEAR(orig_coord0.y(), clone_coord0.y(), ulps(clone_coord0.y()));
    EXPECT_NEAR(orig_coord0.z(), clone_coord0.z(), ulps(clone_coord0.z()));

    // Verify independence - modifying original shouldn't affect clone
    f.original_dense->setCoord(0, gsp::Coord(99.0, 99.0, 99.0));
    EXPECT_NEAR(f.original_dense->coord(0).x(), 99.0, ulps(99.0));
    EXPECT_NEAR(cloned_dense.coord(0).x(), 0.0, ulps(0.0)); // Should remain unchanged

    // Test clone on sparse graph
    auto cloned_sparse = f.original_sparse->clone();
    ASSERT_EQ(cloned_sparse.numNodes(), f.original_sparse->numNodes());
    EXPECT_EQ(cloned_sparse.name(0), f.original_sparse->name(0));
    
    // Verify independence
    f.original_sparse->setCoord(1, gsp::Coord(88.0, 88.0, 88.0));
    EXPECT_NEAR(f.original_sparse->coord(1).x(), 88.0, ulps(88.0));
    EXPECT_NEAR(cloned_sparse.coord(1).x(), 1.0, ulps(1.0)); // Should remain unchanged
}

// Test toSparse method (returns value)
UTEST_F(GraphOperationsTest, ToSparseMethod) {
    GraphOperationsTest_State& f = *utest_fixture->state;
    // Test Dense -> Sparse conversion
    auto sparse_converted = f.original_dense->toSparse();
    
    ASSERT_EQ(sparse_converted.numNodes(), f.original_dense->numNodes());
    EXPECT_EQ(sparse_converted.name(0), f.original_dense->name(0));
    EXPECT_EQ(sparse_converted.name(1), f.original_dense->name(1));
    EXPECT_EQ(sparse_converted.name(2), f.original_dense->name(2));

    // Check coordinates
    auto orig_coord1 = f.original_dense->coord(1);
    auto sparse_coord1 = sparse_converted.coord(1);
    EXPECT_NEAR(orig_coord1.x(), sparse_coord1.x(), ulps(sparse_coord1.x()));
    EXPECT_NEAR(orig_coord1.y(), sparse_coord1.y(), ulps(sparse_coord1.y()));
    EXPECT_NEAR(orig_coord1.z(), sparse_coord1.z(), ulps(sparse_coord1.z()));

    // Check edges
    auto orig_edges = f.original_dense->edges();
    auto sparse_edges = sparse_converted.edges();
    EXPECT_EQ(orig_edges.size(), sparse_edges.size());

    // Verify independence
    f.original_dense->setCoord(2, gsp::Coord(77.0, 77.0, 77.0));
    EXPECT_NEAR(f.original_dense->coord(2).x(), 77.0, ulps(77.0));
    EXPECT_NEAR(sparse_converted.coord(2).x(), 2.0, ulps(2.0)); // Should remain unchanged

    // Test no-op conversion (Sparse -> Sparse should return clone with warning)
    auto sparse_to_sparse = f.original_sparse->toSparse();
    ASSERT_EQ(sparse_to_sparse.numNodes(), f.original_sparse->numNodes());
    EXPECT_EQ(sparse_to_sparse.name(0), f.original_sparse->name(0));
    
    // Verify independence
    f.original_sparse->setCoord(0, gsp::Coord(66.0, 66.0, 66.0));
    EXPECT_NEAR(f.original_sparse->coord(0).x(), 66.0, ulps(66.0));
    EXPECT_NEAR(sparse_to_sparse.coord(0).x(), 0.0, ulps(0.0)); // Should remain unchanged
}

// Test toDense method (returns value)
UTEST_F(GraphOperationsTest, ToDenseMethod) {
    GraphOperationsTest_State& f = *utest_fixture->state;
    // Test Sparse -> Dense conversion
    auto dense_converted = f.original_sparse->toDense();
    
    ASSERT_EQ(dense_converted.numNodes(), f.original_sparse->numNodes());
    EXPECT_EQ(dense_converted.name(0), f.original_sparse->name(0));
    EXPECT_EQ(dense_converted.name(1), f.original_sparse->name(1));
    EXPECT_EQ(dense_converted.name(2), f.original_sparse->name(2));

    // Check coordinates
    auto orig_coord2 = f.original_sparse->coord(2);
    auto dense_coord2 = dense_converted.coord(2);
    EXPECT_NEAR(orig_coord2.x(), dense_coord2.x(), ulps(dense_coord2.x()));
    EXPECT_NEAR(orig_coord2.y(), dense_coord2.y(), ulps(dense_coord2.y()));
    EXPECT_NEAR(orig_coord2.z(), dense_coord2.z(), ulps(dense_coord2.z()));

    // Check edges
    auto orig_edges = f.original_sparse->edges();
    auto dense_edges = dense_converted.edges();
    EXPECT_EQ(orig_edges.size(), dense_edges.size());

    // Verify independence
    f.original_sparse->setCoord(1, gsp::Coord(55.0, 55.0, 55.0));
    EXPECT_NEAR(f.original_sparse->coord(1).x(), 55.0, ulps(55.0));
    EXPECT_NEAR(dense_converted.coord(1).x(), 1.0, ulps(1.0)); // Should remain unchanged

    // Test no-op conversion (Dense -> Dense should return clone with warning)
    auto dense_to_dense = f.original_dense->toDense();
    ASSERT_EQ(dense_to_dense.numNodes(), f.original_dense->numNodes());
    EXPECT_EQ(dense_to_dense.name(0), f.original_dense->name(0));
    
    // Verify independence
    f.original_dense->setCoord(0, gsp::Coord(44.0, 44.0, 44.0));
    EXPECT_NEAR(f.original_dense->coord(0).x(), 44.0, ulps(44.0));
    EXPECT_NEAR(dense_to_dense.coord(0).x(), 0.0, ulps(0.0)); // Should remain unchanged
}

// Test that conversion methods create independent objects
UTEST_F(GraphOperationsTest, ConversionIndependence) {
    // Create original graph
    gsp::DenseGraph original(2);
    original.setCoord(0, gsp::Coord(1.0, 1.0, 1.0));
    original.setCoord(1, gsp::Coord(2.0, 2.0, 2.0));
    
    std::vector<std::string> names = {"orig0", "orig1"};
    original.setNames(names);
    
    std::vector<gsp::Edge> edges = {{0, 1, 1.0}};
    original.setEdges(edges, false);

    // Convert to sparse
    auto sparse_version = original.toSparse();
    
    // Convert back to dense
    auto dense_converted_back = sparse_version.toDense();

    // Modify original
    original.setCoord(0, gsp::Coord(99.0, 99.0, 99.0));
    std::vector<gsp::Edge> new_edges = {{0, 1, 5.0}};
    original.setEdges(new_edges, false);

    // Verify all versions are independent
    EXPECT_NEAR(original.coord(0).x(), 99.0, ulps(99.0));
    EXPECT_NEAR(sparse_version.coord(0).x(), 1.0, ulps(1.0));  // Should be unchanged
    EXPECT_NEAR(dense_converted_back.coord(0).x(), 1.0, ulps(1.0));  // Should be unchanged

    EXPECT_EQ(original.edges().size(), 1);  // New edge added
    EXPECT_EQ(sparse_version.edges().size(), 1);  // Original edge
    EXPECT_EQ(dense_converted_back.edges().size(), 1);  // Original edge
}

// Test mixed operations with smart pointers
UTEST_F(GraphOperationsTest, MixedOperationsWithSmartPointers) {
    // Start with dense graph
    auto dense_ptr = std::make_unique<gsp::DenseGraph>(2);
    dense_ptr->setCoord(0, gsp::Coord(1.0, 1.0, 1.0));
    dense_ptr->setCoord(1, gsp::Coord(2.0, 2.0, 2.0));

    std::vector<std::string> names = {"ptr0", "ptr1"};
    dense_ptr->setNames(names);

    // Clone it
    auto cloned = dense_ptr->clone();

    // Convert to sparse
    auto sparse = dense_ptr->toSparse();

    // Convert cloned to dense (no-op)
    auto dense_again = cloned.toDense();

    // Verify all are independent
    dense_ptr->setCoord(0, gsp::Coord(10.0, 10.0, 10.0));

    EXPECT_NEAR(dense_ptr->coord(0).x(), 10.0, ulps(10.0));
    EXPECT_NEAR(cloned.coord(0).x(), 1.0, ulps(1.0));  // Unchanged
    EXPECT_NEAR(sparse.coord(0).x(), 1.0, ulps(1.0));  // Unchanged
    EXPECT_NEAR(dense_again.coord(0).x(), 1.0, ulps(1.0));  // Unchanged

    // Verify names are preserved
    EXPECT_EQ(dense_ptr->name(0), "ptr0");
    EXPECT_EQ(cloned.name(0), "ptr0");
    EXPECT_EQ(sparse.name(0), "ptr0");
    EXPECT_EQ(dense_again.name(0), "ptr0");
}

// Test threshold functionality in toSparse and toDense methods
UTEST_F(GraphOperationsTest, ThresholdFunctionality) {
    // Create a dense graph with various edge weights
    gsp::DenseGraph dense_graph(4);

    // Add edges with different weights
    std::vector<gsp::Edge> edges = {
        gsp::Edge(0, 1, 0.8),  // High weight
        gsp::Edge(1, 2, 0.3),  // Low weight
        gsp::Edge(2, 3, 0.6),  // Medium weight
        gsp::Edge(0, 3, 0.1)   // Very low weight
    };

    dense_graph.setEdges(edges, true);  // directed

    // Test toSparse with threshold 0.5 (should exclude edges with weight < 0.5)
    auto sparse_threshold = dense_graph.toSparse(0.5);
    
    // Check that only edges with weight >= 0.5 are included
    auto sparse_edges = sparse_threshold.edges();
    
    // Should have edges: (0,1) with weight 0.8 and (2,3) with weight 0.6
    EXPECT_EQ(sparse_edges.size(), 2);
    
    // Verify the edges
    bool found_edge_0_1 = false;
    bool found_edge_2_3 = false;
    
    for (const auto& edge : sparse_edges) {
        if (edge.source() == 0 && edge.target() == 1) {
            EXPECT_NEAR(edge.weight(), 0.8, ulps(0.8));
            found_edge_0_1 = true;
        } else if (edge.source() == 2 && edge.target() == 3) {
            EXPECT_NEAR(edge.weight(), 0.6, ulps(0.6));
            found_edge_2_3 = true;
        }
    }
    
    EXPECT_TRUE(found_edge_0_1);
    EXPECT_TRUE(found_edge_2_3);
    
    // Test toDense with threshold 0.4 (should exclude edges with weight < 0.4)
    auto dense_threshold = sparse_threshold.toDense(0.4);
    
    // Since sparse_threshold already filtered edges < 0.5, and we're applying threshold 0.4,
    // all edges should remain
    auto dense_edges = dense_threshold.edges();
    EXPECT_EQ(dense_edges.size(), 2);
    
    // Test with zero threshold (should include all edges)
    auto sparse_all = dense_graph.toSparse(0.0);
    EXPECT_EQ(sparse_all.edges().size(), 4);
    
    // Test with high threshold (should exclude all edges)
    auto sparse_none = dense_graph.toSparse(1.0);
    EXPECT_EQ(sparse_none.edges().size(), 0);
}
