#include "conftest.hpp"
#include <memory>
#include <vector>

#include "libgsp/Graph.h"

struct GraphDuplicationTest_State {
    std::unique_ptr<gsp::DenseGraph> original_graph;

    GraphDuplicationTest_State() {
        // Create a test graph with some data
        original_graph = std::make_unique<gsp::DenseGraph>(3);

        // Set coordinates and names for the original graph
        original_graph->setCoord(0, gsp::Coord(0.0, 0.0, 0.0));
        original_graph->setCoord(1, gsp::Coord(1.0, 1.0, 1.0));
        original_graph->setCoord(2, gsp::Coord(2.0, 2.0, 2.0));

        std::vector<std::string> names = {"node0", "node1", "node2"};
        original_graph->setNames(names);

        // Set some edges to make sure they get copied too
        std::vector<gsp::Edge> edges = {{0, 1, 1.5}, {1, 2, 2.5}};
        original_graph->setEdges(edges, false); // undirected
    }
};

// Test the clone() method (value-based, preserves concrete type)
struct GraphDuplicationTest {
    GraphDuplicationTest_State* state;
};

UTEST_F_SETUP(GraphDuplicationTest) { utest_fixture->state = new GraphDuplicationTest_State(); }
UTEST_F_TEARDOWN(GraphDuplicationTest) { delete utest_fixture->state; }

UTEST_F(GraphDuplicationTest, CloneMethodCreatesDeepCopy) {
    GraphDuplicationTest_State& f = *utest_fixture->state;
    // Clone the graph using the value-based clone method
    auto cloned_graph = f.original_graph->clone();

    // Verify that the clone has the same properties
    ASSERT_EQ(cloned_graph.numNodes(), f.original_graph->numNodes());
    
    // Check that coordinates are the same
    auto orig_coord_0 = f.original_graph->coord(0);
    auto clone_coord_0 = cloned_graph.coord(0);
    EXPECT_NEAR(orig_coord_0.x(), clone_coord_0.x(), ulps(clone_coord_0.x()));
    EXPECT_NEAR(orig_coord_0.y(), clone_coord_0.y(), ulps(clone_coord_0.y()));
    EXPECT_NEAR(orig_coord_0.z(), clone_coord_0.z(), ulps(clone_coord_0.z()));

    // Check that names are the same
    auto orig_name_0 = f.original_graph->name(0);
    auto clone_name_0 = cloned_graph.name(0);
    EXPECT_EQ(orig_name_0, clone_name_0);

    // Test that modifying the original doesn't affect the clone
    f.original_graph->setCoord(0, gsp::Coord(10.0, 10.0, 10.0));
    auto new_orig_coord_0 = f.original_graph->coord(0);
    auto still_clone_coord_0 = cloned_graph.coord(0);
    
    EXPECT_NEAR(new_orig_coord_0.x(), 10.0, ulps(10.0));
    EXPECT_NEAR(still_clone_coord_0.x(), 0.0, ulps(0.0)); // Should remain unchanged
    EXPECT_NEAR(still_clone_coord_0.y(), 0.0, ulps(0.0));
    EXPECT_NEAR(still_clone_coord_0.z(), 0.0, ulps(0.0));
}

// Test that clone works with sparse graphs too
UTEST(GraphDuplicationSparseTest, CloneWithSparseGraph) {
    // Create a sparse graph
    gsp::SparseGraph sparse_original(4);
    
    // Set some data
    sparse_original.setCoord(0, gsp::Coord(0.0, 0.0, 0.0));
    sparse_original.setCoord(1, gsp::Coord(1.0, 1.0, 1.0));
    std::vector<std::string> names = {"snode0", "snode1", "snode2", "snode3"};
    sparse_original.setNames(names);

    // Set some edges
    std::vector<gsp::Edge> edges = {{0, 1, 1.0}, {2, 3, 2.0}};
    sparse_original.setEdges(edges, true); // directed

    // Test clone method
    auto sparse_cloned = sparse_original.clone();
    ASSERT_EQ(sparse_cloned.numNodes(), sparse_original.numNodes());
    EXPECT_EQ(sparse_cloned.name(0), "snode0");

    // Verify independence
    sparse_original.setCoord(0, gsp::Coord(100.0, 100.0, 100.0));
    EXPECT_NEAR(sparse_original.coord(0).x(), 100.0, ulps(100.0));
    EXPECT_NEAR(sparse_cloned.coord(0).x(), 0.0, ulps(0.0));  // Should be unchanged
}

// Test that the concrete type is preserved with clone()
UTEST_F(GraphDuplicationTest, TypePreservationWithClone) {
    GraphDuplicationTest_State& f = *utest_fixture->state;
    // Using clone() preserves the concrete type, so we can access Graph-specific methods
    auto cloned_dense = f.original_graph->clone();
    
    // We can call Graph-specific methods on the cloned object
    auto weights = cloned_dense.weights();
    EXPECT_EQ(weights.rows(), 3);
    EXPECT_EQ(weights.cols(), 3);

    // Verify that objects are independent
    f.original_graph->setCoord(1, gsp::Coord(99.0, 99.0, 99.0));
    EXPECT_NEAR(cloned_dense.coord(1).x(), 1.0, ulps(1.0));  // Unchanged
}

// A clone has derived matrices of its own: changing the original afterwards does not change them
UTEST_F(GraphDuplicationTest, DerivedMatricesOfAClonePartWaysFromTheOriginal) {
    GraphDuplicationTest_State& f = *utest_fixture->state;
    const auto laplacian = f.original_graph->laplacian();
    EXPECT_EQ(laplacian.rows(), 3);
    EXPECT_EQ(laplacian.cols(), 3);

    auto cloned_graph = f.original_graph->clone();
    const auto cloned_laplacian = cloned_graph.laplacian();
    EXPECT_EQ(cloned_laplacian, laplacian);

    // Modify the original and check that the clone is unaffected
    std::vector<gsp::Edge> new_edges = {{0, 2, 3.0}};
    f.original_graph->setEdges(new_edges, false);

    const auto modified_laplacian = f.original_graph->laplacian();
    EXPECT_NE(modified_laplacian, cloned_laplacian);
    EXPECT_EQ(cloned_graph.laplacian(), cloned_laplacian);  // the clone still has the original edges' laplacian
    EXPECT_NEAR(modified_laplacian(0, 2), -3.0, ulps(-3.0));
    EXPECT_EQ(cloned_graph.edges().size(), 2);  // Should have original 2 edges
    EXPECT_EQ(f.original_graph->edges().size(), 1);  // Should have new 1 edge
}
