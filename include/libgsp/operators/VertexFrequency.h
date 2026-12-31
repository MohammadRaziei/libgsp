#ifndef LIBGSP_OPERATORS_VERTEXFREQUENCY_H
#define LIBGSP_OPERATORS_VERTEXFREQUENCY_H
#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "libgsp/filters/GraphFilter.h"
#include "libgsp/spectral/GraphFourierTransform.h"

namespace gsp {

/// sqrt(n) f .* u_k for every column of f, u_k the eigenvector of the k-th smallest frequency (GSPBox gsp_modulate).
inline Eigen::MatrixXd modulate(GraphFourierTransform& transform, const Eigen::MatrixXd& f, int k) {
    transform.init();
    const Eigen::Index n = transform.size();
    if (!transform.complete() || f.rows() != n || k < 0 || k >= n) {
        throw std::invalid_argument("modulate: needs an exact transform, one row of f per node and 0 <= k < n");
    }
    GraphFourierTransform::densevector unit = GraphFourierTransform::densevector::Zero(transform.coefficientCount());
    unit(transform.spectralOrder()[static_cast<std::size_t>(k)]) = 1;
    const Eigen::VectorXd u = transform.backward(unit);
    return std::sqrt(static_cast<double>(n)) * (u.asDiagonal() * f);
}

/// Every kernel of the bank centered at every node of `nodes`: h_i(S) delta_node, one num_nodes x nodes.size() matrix
/// per kernel (GSPBox gsp_localize).
inline std::vector<gsp::densematrix> localize(const filters::GraphFilter& filter, const std::vector<int>& nodes) {
    const Eigen::Index n = filter.size();
    gsp::densematrix delta = gsp::densematrix::Zero(n, static_cast<Eigen::Index>(nodes.size()));
    for (std::size_t c = 0; c < nodes.size(); ++c) {
        if (nodes[c] < 0 || nodes[c] >= n) throw std::invalid_argument("localize: node out of range");
        delta(nodes[c], static_cast<Eigen::Index>(c)) = 1;
    }
    return filter.analysis(delta);
}

}  // namespace gsp

#endif  // LIBGSP_OPERATORS_VERTEXFREQUENCY_H
