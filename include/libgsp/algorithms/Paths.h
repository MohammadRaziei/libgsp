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

#include "libgsp/BaseGraph.h"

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

// Compressed adjacency built from the edges, so that every kind of graph works the same way.
struct Adjacency {
    std::vector<std::size_t> offset;
    std::vector<std::pair<std::uint32_t, double>> arcs;

    explicit Adjacency(const BaseGraph& graph) : offset(static_cast<std::size_t>(graph.numNodes()) + 1, 0) {
        const std::vector<Edge> edges = graph.edges();
        const bool mirror = !graph.isDirected();
        for (const Edge& e : edges) {
            ++offset[e.source() + 1];
            if (mirror && e.source() != e.target()) ++offset[e.target() + 1];
        }
        for (std::size_t v = 1; v < offset.size(); ++v) offset[v] += offset[v - 1];
        arcs.resize(offset.back());
        std::vector<std::size_t> next(offset.begin(), offset.end() - 1);
        for (const Edge& e : edges) {
            arcs[next[e.source()]++] = {e.target(), e.weight()};
            if (mirror && e.source() != e.target()) arcs[next[e.target()]++] = {e.source(), e.weight()};
        }
    }

    void requireNonNegative() const {
        for (const auto& arc : arcs) {
            if (!(arc.second >= 0.0)) throw std::invalid_argument("shortest path: edge weights must be non-negative");
        }
    }
};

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
    const Adjacency adj(graph);
    adj.requireNonNegative();

    struct Entry {
        double priority, distance;
        std::uint32_t vertex;
        bool operator>(const Entry& o) const { return priority > o.priority; }
    };
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
    open.push({h(source), 0.0, source});
    while (!open.empty()) {
        const Entry top = open.top();
        open.pop();
        if (top.distance > r.distance[top.vertex]) continue;  // outdated entry
        if (top.vertex == target) break;
        for (std::size_t i = adj.offset[top.vertex]; i < adj.offset[top.vertex + 1]; ++i) {
            const auto [next, weight] = adj.arcs[i];
            const double distance = top.distance + weight;
            if (distance < r.distance[next]) {
                r.distance[next] = distance;
                r.parent[next] = top.vertex;
                open.push({distance + h(next), distance, next});
            }
        }
    }
    return r;
}

}  // namespace detail

/// Breadth-first search: distance is the number of edges; weights are ignored.
inline ShortestPaths bfs(const BaseGraph& graph, std::uint32_t source) {
    ShortestPaths r = detail::start(graph, source);
    const detail::Adjacency adj(graph);
    std::queue<std::uint32_t> queue;
    queue.push(source);
    while (!queue.empty()) {
        const std::uint32_t v = queue.front();
        queue.pop();
        for (std::size_t i = adj.offset[v]; i < adj.offset[v + 1]; ++i) {
            const std::uint32_t next = adj.arcs[i].first;
            if (r.distance[next] != kUnreachable) continue;
            r.distance[next] = r.distance[v] + 1.0;
            r.parent[next] = v;
            queue.push(next);
        }
    }
    return r;
}

/// Shortest paths from `source` to every vertex. Throws std::invalid_argument on a negative (or NaN) weight.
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
