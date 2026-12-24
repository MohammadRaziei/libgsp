//
// Helpers shared by the layout algorithms (src/sources/Layout*.cpp).  Not part of the public interface.
//

#ifndef LIBGSP_SOURCES_LAYOUTDETAIL_H
#define LIBGSP_SOURCES_LAYOUTDETAIL_H
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "libgsp/layout/Layout.h"

namespace gsp::layout::detail {

struct Edge {
    std::uint32_t a, b;  // a < b
    double w;
};

/// The edges as a sorted list of distinct pairs a < b: self loops dropped, repeated pairs merged (largest weight).
/// Throws std::invalid_argument when an edge has an end outside 0 .. n - 1.
std::vector<Edge> normalizedEdges(std::uint32_t n, const EdgeList& edges);

/// Neighbour lists (compressed rows) of the undirected graph given by `edges`.
struct Adjacency {
    std::vector<std::uint32_t> start;  // n + 1 offsets into `neighbor`
    std::vector<std::uint32_t> neighbor;
    std::vector<double> weight;

    [[nodiscard]] std::uint32_t degree(std::uint32_t v) const { return start[v + 1] - start[v]; }
};
Adjacency buildAdjacency(std::uint32_t n, const std::vector<Edge>& edges);

/// Throws std::invalid_argument unless dim is 2 or 3.
void checkDim(int dim, const char* who);

/// Centres `pos` (n x dim, row-major) on the origin and scales it so that its largest |coordinate| is `scale`.
void centerAndScale(std::vector<double>& pos, std::uint32_t n, int dim, double scale);

/// Point `index` of `count` points spread evenly over the sphere of radius `radius` (Fibonacci spiral from the pole
/// z = +radius to the pole z = -radius); written to out[0..2].
void fibonacciSphere(std::uint32_t count, std::uint32_t index, double radius, double* out);

/// n x 3 matrix from `pos` (n x dim, row-major); the columns beyond `dim` are 0.
Eigen::MatrixXd toMatrix(const std::vector<double>& pos, std::uint32_t n, int dim);

/// Connected component of every node, numbered in the order of each component's smallest node.
std::vector<std::uint32_t> componentLabels(std::uint32_t n, const std::vector<Edge>& edges, std::uint32_t& count);

/// Places finished component layouts side by side in the x-y plane (shelf packing, tallest first) and returns the
/// coordinates of all nodes (n x 3). `parts[c]` holds the coordinates of the nodes of component c in node order.
Eigen::MatrixXd packBoxes(const std::vector<std::uint32_t>& label, std::vector<Eigen::MatrixXd> parts, int dim,
                          double scale);

/// Lays out every component of a disconnected graph on its own with `self`, then packs the results. Without edges
/// between two components nothing fixes their distance, so a force model would push them apart arbitrarily.
/// Returns nullopt for a connected graph: the caller then lays it out as a whole.
template <class L>
std::optional<Eigen::MatrixXd> packComponents(const L& self, std::uint32_t n, const std::vector<Edge>& edges, int dim,
                                              double scale) {
    std::uint32_t count = 0;
    const std::vector<std::uint32_t> label = componentLabels(n, edges, count);
    if (count <= 1) return std::nullopt;

    std::vector<std::uint32_t> local(n), size(count, 0);
    for (std::uint32_t v = 0; v < n; ++v) local[v] = size[label[v]]++;
    std::vector<EdgeList> sub(count);
    for (const Edge& e : edges) sub[label[e.a]].emplace_back(local[e.a], local[e.b], e.w);

    std::vector<Eigen::MatrixXd> parts(count);
    for (std::uint32_t c = 0; c < count; ++c) {
        parts[c] = size[c] == 1 ? Eigen::MatrixXd::Zero(1, 3).eval() : self.compute(size[c], sub[c]);
    }
    return packBoxes(label, std::move(parts), dim, scale);
}

}  // namespace gsp::layout::detail

#endif  // LIBGSP_SOURCES_LAYOUTDETAIL_H
