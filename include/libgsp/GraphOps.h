// Operations on whole graphs, as free functions: in-place edge transforms, induced subgraphs and line graphs.
#ifndef LIBGSP_GRAPHOPS_H
#define LIBGSP_GRAPHOPS_H
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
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

/// The line graph of an undirected graph, of the same type: one vertex per edge (in the order of (i, j)), joined with
/// weight 1 when the two edges share a vertex.  Self loops are ignored.  With coordinates, a vertex sits at the
/// midpoint of its edge.
template <class G>
G lineGraph(const G& graph) {
    if (graph.isDirected()) throw std::invalid_argument("lineGraph: needs an undirected graph");
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ends;
    for (const Edge& e : graph.edges()) {
        const std::uint32_t s = e.source(), t = e.target();
        if (s != t) ends.emplace_back(std::min(s, t), std::max(s, t));
    }
    std::sort(ends.begin(), ends.end());

    const auto size = static_cast<std::uint32_t>(ends.size());
    std::vector<Edge> edges;
    std::vector<std::vector<std::uint32_t>> incident(graph.numNodes());
    for (std::uint32_t e = 0; e < size; ++e) {
        for (const std::uint32_t v : {ends[e].first, ends[e].second}) {
            for (const std::uint32_t other : incident[v]) edges.emplace_back(other, e, 1.0);
            incident[v].push_back(e);
        }
    }
    G line(size);
    line.setEdges(edges, false);

    if (graph.coords().rows() > 0) {
        VertexGraph::CoordMat coords(static_cast<Eigen::Index>(size), 3);
        for (std::uint32_t e = 0; e < size; ++e)
            coords.row(e) = (graph.coords().row(ends[e].first) + graph.coords().row(ends[e].second)) / 2;
        line.setCoords(coords);
    }
    return line;
}

}  // namespace gsp

#endif  // LIBGSP_GRAPHOPS_H
