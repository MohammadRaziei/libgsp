//
// Created by Mohammad on 8/22/2025.
//

#include "libgsp/Graph.h"
#include "libgsp/utils/Logging.h"

uint32_t countNumNodes(const gsp::BaseGraph& graph) {
    auto logger = gsp::logging::getLogger("countNumNodes");
    HTTPP_LOG(*logger, info) << "graph type: " << graph.type();
    uint32_t count_nodes = 0;
    for (auto it = graph.begin(); it != graph.end(); ++it) {
//        it->coord.setX(10);
        HTTPP_LOG(*logger, info) << "Node " << it->id << ": " << it->name << " @ (" << httpp::logging::sformat("%.5g", it->coord.x()) << "," << httpp::logging::sformat("%.5g", it->coord.y()) << "," << httpp::logging::sformat("%.5g", it->coord.z()) << ")";
        ++count_nodes;
    }
    HTTPP_LOG(*logger, info) << "There is " << count_nodes << " nodes";
    return count_nodes;
}

uint32_t countNumEdges(const gsp::BaseGraph& graph) {
    auto logger = gsp::logging::getLogger("countNumEdges");

    uint32_t num_edges = 0;
    auto edge_gen = graph.iterEdges();
    while (auto edge = edge_gen.next()) {
        HTTPP_LOG(*logger, info) << "Edge: from[" << edge->source() << "] to[" << edge->target() << "] weight[" << httpp::logging::sformat("%.5g", edge->weight()) << "]";
        ++num_edges;
    }

    HTTPP_LOG(*logger, info) << "There is " << num_edges << " edges";
    return num_edges;
}


int main(int argc, char** argv) {
    gsp::logging::basicConfig(argc, argv, gsp::logging::level::debug);
    auto logger = gsp::logging::getLogger();

    logger->info("Sample 01: Iterating over nodes and edges");

    std::vector<gsp::Edge>  edges      = {{0, 0},{0,1, 3},{0,2},{1,2},{2,3}};
    std::vector<gsp::Coord> coords_vec = {{0,0}, {2,0}, {1,-1}, {3,-1}};

    const uint32_t num_nodes = 4;

    // Build graph
    gsp::DenseGraph graph(num_nodes);

    countNumNodes(graph);

    graph.setCoords(coords_vec);

    countNumNodes(graph);

    graph.setNames({"A", "B", "C", "D"});

    countNumNodes(graph);


    countNumEdges(graph);


    graph.setEdges(edges);           // fills graph.weights


    countNumEdges(graph);


    logger->info("Testing reversed iterator functionality:");
    for (auto it = graph.rbegin(); it != graph.rend(); ++it) {
        HTTPP_LOG(*logger, info) << "reversed: Node " << it->id << ": " << it->name << " @ (" << httpp::logging::sformat("%.5g", it->coord.x()) << "," << httpp::logging::sformat("%.5g", it->coord.y()) << "," << httpp::logging::sformat("%.5g", it->coord.z()) << ")";
    }

    // Test the new iterator functionality
    logger->info("Testing new iterator functionality:");

    // Test range-based for loop
    logger->info("Range-based for loop:");
    for (const auto& node : graph) {
        HTTPP_LOG(*logger, info) << "  Node ID: " << node.id << ", Name: " << node.name << ", Coord: (" << httpp::logging::sformat("%.5g", node.coord.x()) << "," << httpp::logging::sformat("%.5g", node.coord.y()) << "," << httpp::logging::sformat("%.5g", node.coord.z()) << ")";
    }

    // Test non-const begin/end
    logger->info("Non-const begin to end:");
    for (auto it = graph.begin(); it != graph.end(); ++it) {
        auto& coord = it->coord;
        coord.set(coord.x() * 2, coord.y() * 2, coord.z() + 1);
        HTTPP_LOG(*logger, info) << "  Node ID: " << it->id << ", Name: " << it->name << ", Coord: (" << httpp::logging::sformat("%.5g", it->coord.x()) << "," << httpp::logging::sformat("%.5g", it->coord.y()) << "," << httpp::logging::sformat("%.5g", it->coord.z()) << ")";
    }

    // Test const begin/end
    logger->info("Const begin to end:");
    const gsp::BaseGraph& const_graph = graph;
    for (auto it = const_graph.begin(); it != const_graph.end(); ++it) {
        // it->coord.setCoord(2, 2, 2); // ERROR
        HTTPP_LOG(*logger, info) << "  Node ID: " << it->id << ", Name: " << it->name << ", Coord: (" << httpp::logging::sformat("%.5g", it->coord.x()) << "," << httpp::logging::sformat("%.5g", it->coord.y()) << "," << httpp::logging::sformat("%.5g", it->coord.z()) << ")";
    }

    // Test cbegin/cend
    logger->info("cbegin to cend:");
    for (auto it = const_graph.cbegin(); it != const_graph.cend(); ++it) {
        HTTPP_LOG(*logger, info) << "  Node ID: " << it->id << ", Name: " << it->name << ", Coord: (" << httpp::logging::sformat("%.5g", it->coord.x()) << "," << httpp::logging::sformat("%.5g", it->coord.y()) << "," << httpp::logging::sformat("%.5g", it->coord.z()) << ")";
    }

    // Test new EdgeGenerator functionality
    logger->info("Testing EdgeGenerator with iterEdges:");

    {
        auto dense_graph = graph.toDense();
        HTTPP_LOG(*logger, info) << "graph type: " << dense_graph.type() << "; expected: DenseGraph";
        auto edge_gen = dense_graph.iterEdges();
        logger->info("Dense graph edges via iterEdges:");
        int edge_count = 0;
        while (const auto edge = edge_gen.next()) {
//            *edge = 10; // error
            HTTPP_LOG(*logger, info) << "  Edge " << edge_count++ << ": from " << edge->source() << " to " << edge->target() << " with weight " << httpp::logging::sformat("%.5g", edge->weight());
        }
    }

    // Test sparse graph edges
    {
        const auto sparse_graph = graph.toSparse();
        HTTPP_LOG(*logger, info) << "graph type: " << sparse_graph.type() << "; expected: SparseGraph";
        auto edge_gen = sparse_graph.iterEdges();
        logger->info("Sparse graph edges via iterEdges:");
        int edge_count = 0;
        while (auto edge = edge_gen.next()) {
//            *edge = 3; // error
            HTTPP_LOG(*logger, info) << "  Edge " << edge_count++ << ": from " << edge->source() << " to " << edge->target() << " with weight " << httpp::logging::sformat("%.5g", edge->weight());
        }
    }

    // Test edge iteration with threshold
    {
        auto dense_graph = graph.toDense();
        HTTPP_LOG(*logger, info) << "graph type: " << dense_graph.type() << "; expected: DenseGraph";
        auto edge_gen = dense_graph.iterEdges(0.5); // threshold of 0.5
        logger->info("Dense graph edges with threshold 0.5:");
        int edge_count = 0;
        while (auto edge = edge_gen.next()) {
            *edge *= 10;
            HTTPP_LOG(*logger, info) << "  Edge " << edge_count++ << ": from " << edge->source() << " to " << edge->target() << " with weight " << httpp::logging::sformat("%.5g", edge->weight());
        }
    }

    // Test reset functionality
    {
        const auto dense_graph = graph.toDense();
        HTTPP_LOG(*logger, info) << "graph type: " << dense_graph.type() << "; expected: DenseGraph";

        auto edge_gen = dense_graph.iterEdges();
        logger->info("Testing reset functionality:");

        // Get first edge
        if (auto edge = edge_gen.next()) {
            HTTPP_LOG(*logger, info) << "  First edge: from " << edge->source() << " to " << edge->target() << " with weight " << httpp::logging::sformat("%.5g", edge->weight());
        }

        // Reset the generator
        edge_gen.reset();

        // Get first edge again
        if (auto edge = edge_gen.next()) {
            HTTPP_LOG(*logger, info) << "  First edge after reset: from " << edge->source() << " to " << edge->target() << " with weight " << httpp::logging::sformat("%.5g", edge->weight());
        }
    }

    // Test enhanced VertexIterator functionality
    logger->info("Testing enhanced VertexIterator functionality:");

    // Test arithmetic operations
    logger->info("Testing iterator arithmetic:");
    auto begin_it = graph.begin();
    auto end_it = graph.end();
    HTTPP_LOG(*logger, info) << "Graph has " << end_it - begin_it << " nodes";

    // Test += operator
    auto it = graph.begin();
    HTTPP_LOG(*logger, info) << ("First node: ID=") << it->id << (", Name=") << it->name;
    it += 2;
    HTTPP_LOG(*logger, info) << ("After += 2: ID=") << it->id << (", Name=") << it->name;

    // Test -= operator
    it -= 1;
    HTTPP_LOG(*logger, info) << ("After -= 1: ID=") << it->id << (", Name=") << it->name;

    // Test + operator
    auto it_plus_2 = graph.begin() + 2;
    HTTPP_LOG(*logger, info) << ("Iterator + 2: ID=") << it_plus_2->id << (", Name=") << it_plus_2->name;

    // Test - operator
    auto it_minus_1 = it_plus_2 - 1;
    HTTPP_LOG(*logger, info) << ("Iterator - 1: ID=") << it_minus_1->id << (", Name=") << it_minus_1->name;

    // Test subscript operator
    logger->info("Testing subscript operator:");
    auto start_it = graph.begin();
    HTTPP_LOG(*logger, info) << ("start_it[0]: ID=") << start_it[0].id << (", Name=") << start_it[0].name;
    HTTPP_LOG(*logger, info) << ("start_it[1]: ID=") << start_it[1].id << (", Name=") << start_it[1].name;
    HTTPP_LOG(*logger, info) << ("start_it[2]: ID=") << start_it[2].id << (", Name=") << start_it[2].name;

    // Test comparison operators
    logger->info("Testing comparison operators:");
    auto it1 = graph.begin();
    auto it2 = graph.begin() + 1;
    HTTPP_LOG(*logger, info) << "it1 < it2: " << (it1 < it2);
    HTTPP_LOG(*logger, info) << "it1 <= it2: " << (it1 <= it2);
    HTTPP_LOG(*logger, info) << "it1 > it2: " << (it1 > it2);
    HTTPP_LOG(*logger, info) << "it1 >= it1: " << (it1 >= it1);

    // Test random access iteration
    logger->info("Testing random access iteration:");
    for (int i = 0; i < (graph.end() - graph.begin()); ++i) {
        auto node_it = graph.begin() + i;
        HTTPP_LOG(*logger, info) << "  Node at index " << i << (": ID=") << node_it->id << (", Name=") << node_it->name;
    }

    // Test const iterator functionality
    logger->info("Testing const iterator functionality:");
    auto const_begin = const_graph.begin();
    auto const_end = const_graph.end();
    HTTPP_LOG(*logger, info) << ("Const iterator arithmetic: distance = ") << const_end - const_begin;

    auto const_it = const_graph.begin() + 1;
    HTTPP_LOG(*logger, info) << ("Const iterator at position 1: ID=") << const_it->id << (", Name=") << const_it->name;

    // Test iterator subtraction
    logger->info("Testing iterator subtraction:");
    auto pos1 = graph.begin() + 1;
    auto pos3 = graph.begin() + 3;
    HTTPP_LOG(*logger, info) << "Distance between position 3 and 1: " << pos3 - pos1;

    // Test threshold functionality in toSparse and toDense methods
    logger->info("Testing threshold functionality in toSparse and toDense methods:");
    {
        // Create a new graph with various edge weights for threshold testing
        gsp::DenseGraph test_graph(4);

        // Add edges with different weights
        std::vector<gsp::Edge> test_edges = {
            gsp::Edge(0, 1, 0.8),  // High weight
            gsp::Edge(1, 2, 0.3),  // Low weight
            gsp::Edge(2, 3, 0.6),  // Medium weight
            gsp::Edge(0, 3, 0.1)   // Very low weight
        };

        test_graph.setEdges(test_edges, true);

        HTTPP_LOG(*logger, info) << "Original graph has " << test_graph.edges().size() << " edges";

        // Test toSparse with threshold 0.5 (should exclude edges with weight <= 0.5)
        auto sparse_thresh = test_graph.toSparse(0.5);
        auto sparse_edges_thresh = sparse_thresh.edges();

        HTTPP_LOG(*logger, info) << "Sparse graph with threshold 0.5 has " << sparse_edges_thresh.size() << " edges:";
        for (const auto& edge : sparse_edges_thresh) {
            HTTPP_LOG(*logger, info) << "  Edge: " << edge.source() << " -> " << edge.target() << " with weight " << httpp::logging::sformat("%.5g", edge.weight());
        }

        // Verify that only edges with weight > 0.5 are present
        bool all_above_threshold = true;
        for (const auto& edge : sparse_edges_thresh) {
            if (edge.weight() <= 0.5) {
                all_above_threshold = false;
                HTTPP_LOG(*logger, error) << "ERROR: Found edge with weight " << edge.weight() << " <= 0.5";
            }
        }

        if (all_above_threshold) {
            logger->info("SUCCESS: All edges in sparse graph have weight > 0.5");
        } else {
            logger->error("FAILURE: Some edges in sparse graph have weight <= 0.5");
        }

        // Test toDense with threshold 0.4
        auto dense_thresh = sparse_thresh.toDense(0.4);
        auto dense_edges_thresh = dense_thresh.edges();

        HTTPP_LOG(*logger, info) << "Dense graph converted back with threshold 0.4 has " << dense_edges_thresh.size() << " edges:";
        for (const auto& edge : dense_edges_thresh) {
            HTTPP_LOG(*logger, info) << "  Edge: " << edge.source() << " -> " << edge.target() << " with weight " << httpp::logging::sformat("%.5g", edge.weight());
        }

        // Verify that only edges with weight > 0.4 are present
        all_above_threshold = true;
        for (const auto& edge : dense_edges_thresh) {
            if (edge.weight() <= 0.4) {
                all_above_threshold = false;
                HTTPP_LOG(*logger, error) << "ERROR: Found edge with weight " << edge.weight() << " <= 0.4";
            }
        }

        if (all_above_threshold) {
            logger->info("SUCCESS: All edges in dense graph have weight > 0.4");
        } else {
            logger->error("FAILURE: Some edges in dense graph have weight <= 0.4");
        }
    }

    logger->info("All enhanced iterator functionality tests completed!");
    logger->info("All threshold functionality tests completed!");

    return 0;
}
