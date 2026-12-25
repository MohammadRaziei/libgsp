// Traversal and shortest paths on any gsp::BaseGraph. Edge weights are costs, read as they are.
#ifndef LIBGSP_ALGORITHMS_PATHS_H
#define LIBGSP_ALGORITHMS_PATHS_H
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include "libgsp/GraphOps.h"

namespace gsp::algorithms {

inline constexpr std::uint32_t kNoVertex = std::numeric_limits<std::uint32_t>::max();
inline constexpr double kUnreachable = std::numeric_limits<double>::infinity();

/// Distances from one source (number of edges for bfs) and the tree of the paths.
struct ShortestPaths {
    std::uint32_t source = 0;
    std::vector<double> distance;       ///< kUnreachable where there is no path
    std::vector<std::uint32_t> parent;  ///< kNoVertex for the source and unreachable vertices

    /// source ... target; empty if target is unreachable.
    std::vector<std::uint32_t> path(std::uint32_t target) const {
        if (target >= distance.size()) throw std::out_of_range("path: vertex out of range");
        std::vector<std::uint32_t> out;
        if (distance[target] == kUnreachable) return out;
        for (std::uint32_t v = target; v != kNoVertex; v = parent[v]) out.push_back(v);
        std::reverse(out.begin(), out.end());
        return out;
    }
};

/// One path between two vertices.
struct PathResult {
    std::vector<std::uint32_t> vertices;  ///< source ... target; empty if there is no path
    double cost = kUnreachable;
};

namespace detail {

// The out-arcs of a vertex, f(target, weight) for every weight != 0. A sparse or dense graph is read where it is
// stored (its matrix is symmetric when the graph is undirected); nothing is built or copied.
template <class Matrix>
struct MatrixArcs {
    const Matrix& weights;

    template <class F>
    void forEach(std::uint32_t u, F&& f) const {
        if constexpr (gsp::types::is_eigen_sparse<Matrix>::value) {
            static_assert(Matrix::IsRowMajor, "rows are the out-arcs");
            for (typename Matrix::InnerIterator it(weights, u); it; ++it) {
                if (it.value() != 0) f(static_cast<std::uint32_t>(it.col()), static_cast<double>(it.value()));
            }
        } else {
            for (Eigen::Index v = 0; v < weights.cols(); ++v) {
                const auto w = weights(u, v);
                if (w != 0) f(static_cast<std::uint32_t>(v), static_cast<double>(w));
            }
        }
    }
};

// Compressed adjacency built from the edges, for the graphs that do not store their rows (EdgeGraph, and any other).
struct Adjacency {
    std::vector<std::size_t> offset;
    std::vector<std::pair<std::uint32_t, double>> arcs;

    template <class F>
    void forEach(std::uint32_t u, F&& f) const {
        for (std::size_t i = offset[u]; i < offset[u + 1]; ++i) f(arcs[i].first, arcs[i].second);
    }

    explicit Adjacency(const BaseGraph& graph) : offset(static_cast<std::size_t>(graph.numNodes()) + 1, 0) {
        const bool mirror = !graph.isDirected();
        gsp::forEachEdge(graph, [&](std::uint32_t s, std::uint32_t t, double) {
            ++offset[s + 1];
            if (mirror && s != t) ++offset[t + 1];
        });
        for (std::size_t v = 1; v < offset.size(); ++v) offset[v] += offset[v - 1];
        arcs.resize(offset.back());
        std::vector<std::size_t> next(offset.begin(), offset.end() - 1);
        gsp::forEachEdge(graph, [&](std::uint32_t s, std::uint32_t t, double w) {
            arcs[next[s]++] = {t, w};
            if (mirror && s != t) arcs[next[t]++] = {s, w};
        });
    }
};

// Calls run(arcs) with the fastest access to this graph; the type is looked up once per search, not per edge.
template <class Run>
void withArcs(const BaseGraph& graph, Run&& run) {
    if (const auto* sparse = dynamic_cast<const gsp::SparseGraph*>(&graph)) run(MatrixArcs<gsp::sparsematrix>{sparse->weights()});
    else if (const auto* dense = dynamic_cast<const gsp::DenseGraph*>(&graph)) run(MatrixArcs<gsp::densematrix>{dense->weights()});
    else run(Adjacency(graph));
}

inline ShortestPaths start(const BaseGraph& graph, std::uint32_t source) {
    if (source >= graph.numNodes()) throw std::out_of_range("source vertex out of range");
    ShortestPaths r;
    r.source = source;
    r.distance.assign(graph.numNodes(), kUnreachable);
    r.parent.assign(graph.numNodes(), kNoVertex);
    r.distance[source] = 0.0;
    return r;
}

// Best-first search: Dijkstra with h = 0, A* otherwise. Stops at `target` (kNoVertex: never).
// A vertex is expanded again if a shorter way to it shows up, so h only has to be admissible.
template <class H>
ShortestPaths bestFirst(const BaseGraph& graph, std::uint32_t source, std::uint32_t target, H&& h) {
    ShortestPaths r = start(graph, source);
    struct Entry {
        double priority, distance;
        std::uint32_t vertex;
        bool operator>(const Entry& o) const { return priority > o.priority; }
    };
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
    open.push({h(source), 0.0, source});
    withArcs(graph, [&](const auto& arcs) {
        while (!open.empty()) {
            const Entry top = open.top();
            open.pop();
            if (top.distance > r.distance[top.vertex]) continue;  // outdated entry
            if (top.vertex == target) break;
            arcs.forEach(top.vertex, [&](std::uint32_t next, double weight) {
                if (!(weight >= 0.0)) throw std::invalid_argument("shortest path: edge weights must be non-negative");
                const double distance = top.distance + weight;
                if (distance < r.distance[next]) {
                    r.distance[next] = distance;
                    r.parent[next] = top.vertex;
                    open.push({distance + h(next), distance, next});
                }
            });
        }
    });
    return r;
}

}  // namespace detail

/// Breadth-first search: distance is the number of edges; weights are ignored.
inline ShortestPaths bfs(const BaseGraph& graph, std::uint32_t source) {
    ShortestPaths r = detail::start(graph, source);
    std::queue<std::uint32_t> queue;
    queue.push(source);
    detail::withArcs(graph, [&](const auto& arcs) {
        while (!queue.empty()) {
            const std::uint32_t v = queue.front();
            queue.pop();
            arcs.forEach(v, [&](std::uint32_t next, double) {
                if (r.distance[next] != kUnreachable) return;
                r.distance[next] = r.distance[v] + 1.0;
                r.parent[next] = v;
                queue.push(next);
            });
        }
    });
    return r;
}

/// Shortest paths from `source` to every vertex. Throws std::invalid_argument when the search meets a negative (or NaN) weight.
inline ShortestPaths dijkstra(const BaseGraph& graph, std::uint32_t source) {
    return detail::bestFirst(graph, source, kNoVertex, [](std::uint32_t) { return 0.0; });
}

/// A* from `source` to `target`. heuristic(v) estimates the cost from v to target and must never exceed it,
/// otherwise the path may not be the shortest.
template <class Heuristic>
PathResult astar(const BaseGraph& graph, std::uint32_t source, std::uint32_t target, Heuristic&& heuristic) {
    if (target >= graph.numNodes()) throw std::out_of_range("target vertex out of range");
    const ShortestPaths r = detail::bestFirst(graph, source, target, heuristic);
    return {r.path(target), r.distance[target]};
}

}  // namespace gsp::algorithms

#endif  // LIBGSP_ALGORITHMS_PATHS_H
