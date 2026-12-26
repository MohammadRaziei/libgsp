#ifndef LIBGSP_GRAPH_IO_H
#define LIBGSP_GRAPH_IO_H
#pragma once

// Saving and loading graphs. The format follows the extension of the path:
//   .graphml   text, for exchange with other tools (NetworkX, igraph, Gephi)
//   .gsp       binary, little-endian, for speed and size (layout in src/sources/GspFormat.cpp)
// Both keep the direction, the edges with their weights (as float64), and the coordinates and names when set.
// Named node signals (float or double) can be saved along. A .gsp file keeps every value and the mask; a GraphML
// file leaves a masked value out, so what was behind the mask is read back as 0.

#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>

#include "libgsp/BaseGraph.h"
#include "libgsp/Graph.h"
#include "libgsp/io/SignalIO.h"
#include "libgsp/utils/Export.h"

namespace gsp::io {

// What a file holds, independent of the kind of graph.
struct GraphData {
    uint32_t num_nodes = 0;
    bool directed = true;
    std::vector<gsp::Edge> edges;       // an undirected edge is listed once
    std::vector<std::string> names;     // empty, or one per node
    gsp::VertexGraph::CoordMat coords;  // no rows, or one per node
    std::vector<StoredSignal> signals;  // in file order
};

// Both throw std::invalid_argument for an unknown extension or a malformed file, std::runtime_error on I/O errors.
// save() writes a temporary file first, so a failure leaves an existing file as it was.
// Every signal needs one value per node and a name of its own.
GSP_API void write(const gsp::BaseGraph& graph, const std::filesystem::path& path, const std::vector<StoredSignal>& signals);
GSP_API GraphData read(const std::filesystem::path& path);

inline void save(const gsp::BaseGraph& graph, const std::filesystem::path& path) { write(graph, path, {}); }
inline void save(const gsp::BaseGraph& graph, const std::filesystem::path& path, const gsp::SignalSet<double>& signals) {
    write(graph, path, detail::stored(signals));
}
inline void save(const gsp::BaseGraph& graph, const std::filesystem::path& path, const gsp::SignalSet<float>& signals) {
    write(graph, path, detail::stored(signals));
}

// load<SparseGraph>: from a .gsp file the matrix is filled from the stored arrays, without a list of edges.
GSP_API gsp::SparseGraph loadSparse(const std::filesystem::path& path);

// GraphT: any graph with a (num_nodes) constructor, e.g. SparseGraph, DenseGraph, EdgeGraph (undirected only).
// Include the header of GraphT where this is called.
template <class GraphT>
GraphT load(const std::filesystem::path& path) {
    if constexpr (std::is_same_v<GraphT, gsp::SparseGraph>) {
        return loadSparse(path);
    } else {
        const GraphData data = read(path);
        GraphT graph(data.num_nodes);
        graph.setEdges(data.edges, data.directed);
        if (!data.names.empty()) graph.setNames(data.names);
        if (data.coords.rows() > 0) graph.setCoords(data.coords);
        return graph;
    }
}

}  // namespace gsp::io
#endif  // LIBGSP_GRAPH_IO_H
