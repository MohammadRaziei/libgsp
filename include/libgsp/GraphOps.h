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

namespace detail {

template <class Matrix, class F>
void forEachStored(const Matrix& weights, bool is_directed, double thresh, F& f) {
    const auto visit = [&](Eigen::Index r, Eigen::Index c, double w) {
        if ((is_directed || r <= c) && !(std::abs(w) <= thresh)) f(static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(c), w);
    };
    if constexpr (gsp::types::is_eigen_sparse<Matrix>::value) {
        for (Eigen::Index k = 0; k < weights.outerSize(); ++k) {
            for (typename Matrix::InnerIterator it(weights, k); it; ++it) visit(it.row(), it.col(), static_cast<double>(it.value()));
        }
    } else {
        for (Eigen::Index r = 0; r < weights.rows(); ++r) {
            for (Eigen::Index c = is_directed ? 0 : r; c < weights.cols(); ++c) visit(r, c, static_cast<double>(weights(r, c)));
        }
    }
}

}  // namespace detail

/// Calls f(source, target, weight) for every edge that iterEdges(thresh) gives, in the same order. The fastest way
/// over the edges: the type of the graph is looked up once and the loop over its storage is inlined with f.
/// Do not change the structure of the graph from f.
template <class F>
void forEachEdge(const BaseGraph& graph, F&& f, double thresh = 0.0) {
    if (const auto* sparse = dynamic_cast<const gsp::SparseGraph*>(&graph)) {
        detail::forEachStored(sparse->weights(), graph.isDirected(), thresh, f);
    } else if (const auto* dense = dynamic_cast<const gsp::DenseGraph*>(&graph)) {
        detail::forEachStored(dense->weights(), graph.isDirected(), thresh, f);
    } else if (const auto* list = dynamic_cast<const gsp::EdgeGraph*>(&graph)) {
        const auto& set = list->edgeSet();
        const auto& weights = list->edgeWeights();
        for (std::size_t e = 0; e < weights.size(); ++e) {
            if (std::abs(weights[e]) <= thresh) continue;
            const auto i = static_cast<Eigen::Index>(e);
            f(static_cast<std::uint32_t>(set.row(i)), static_cast<std::uint32_t>(set.col(i)), weights[e]);
        }
    } else {
        for (const gsp::Edge& e : graph.iterEdges(thresh)) f(e.source(), e.target(), e.weight());
    }
}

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
