//
// Helpers shared by the layout algorithms (src/sources/Layout*.cpp).  Not part of the public interface.
//

#ifndef LIBGSP_SOURCES_LAYOUTDETAIL_H
#define LIBGSP_SOURCES_LAYOUTDETAIL_H
#pragma once

#include <cstdint>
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

}  // namespace gsp::layout::detail

#endif  // LIBGSP_SOURCES_LAYOUTDETAIL_H
