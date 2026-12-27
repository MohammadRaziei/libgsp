// Operations on whole graphs, as free functions: in-place edge transforms and induced subgraphs.
#ifndef LIBGSP_GRAPHOPS_H
#define LIBGSP_GRAPHOPS_H
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "libgsp/EdgeGraph.h"
#include "libgsp/Graph.h"

namespace gsp {

/// Replaces the weight of every edge by f(weight) or f(edge), in place. Clone first to keep the original.
/// An undirected edge is given to f once. All new weights are computed before any is written, so the graph is
/// unchanged if f throws. An edge whose new weight is 0 is no longer visited by iterEdges().
template <class F>
void transformWeights(BaseGraph& graph, F&& f) {
    const std::vector<Edge> edges = graph.edges();
    std::vector<double> weights;
    weights.reserve(edges.size());
    for (const Edge& e : edges) {
        if constexpr (std::is_invocable_v<F&, double>) weights.push_back(static_cast<double>(f(e.weight())));
        else weights.push_back(static_cast<double>(f(e)));
    }
    for (std::size_t i = 0; i < edges.size(); ++i) graph.setEdgeWeight(edges[i].source(), edges[i].target(), weights[i]);
}

/// Keeps only the edges for which keep(edge) is true, in place; the vertices stay.
/// The graph is unchanged if keep throws. Stored edges of weight 0 are dropped.
template <class Predicate>
void filterEdges(BaseGraph& graph, Predicate&& keep) {
    std::vector<Edge> kept;
    for (const Edge& e : graph.edges()) {
        if (keep(e)) kept.push_back(e);
    }
    graph.setEdges(kept, graph.isDirected());
}

/// A new graph of the same type on the vertices `nodes`: vertex i of the result is nodes[i] of `graph`.
/// Coordinates and names follow their vertices. Throws std::invalid_argument on a repeated or out of range vertex.
template <class G>
G inducedSubgraph(const G& graph, const std::vector<std::uint32_t>& nodes) {
    constexpr auto absent = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> index(graph.numNodes(), absent);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const std::uint32_t v = nodes[i];
        if (v >= graph.numNodes()) throw std::invalid_argument("inducedSubgraph: vertex out of range: " + std::to_string(v));
        if (index[v] != absent) throw std::invalid_argument("inducedSubgraph: repeated vertex: " + std::to_string(v));
        index[v] = static_cast<std::uint32_t>(i);
    }

    std::vector<Edge> edges;
    for (const Edge& e : graph.edges()) {
        const std::uint32_t s = index[e.source()], t = index[e.target()];
        if (s != absent && t != absent) edges.emplace_back(s, t, e.weight());
    }

    G sub(static_cast<std::uint32_t>(nodes.size()));
    sub.setEdges(edges, graph.isDirected());

    if (graph.coords().rows() > 0) {
        VertexGraph::CoordMat coords(static_cast<Eigen::Index>(nodes.size()), 3);
        for (std::size_t i = 0; i < nodes.size(); ++i) coords.row(static_cast<Eigen::Index>(i)) = graph.coords().row(nodes[i]);
        sub.setCoords(coords);
    }
    if (!graph.names().empty()) {
        std::vector<std::string> names;
        names.reserve(nodes.size());
        for (const std::uint32_t v : nodes) names.push_back(graph.names()[v]);
        sub.setNames(names);
    }
    return sub;
}

}  // namespace gsp

#endif  // LIBGSP_GRAPHOPS_H
