#ifndef LIBGSP_SPECTRAL_LAPLACIANEIGENMAPS_H
#define LIBGSP_SPECTRAL_LAPLACIANEIGENMAPS_H
#pragma once

#include <cmath>
#include <stdexcept>

#include <Eigen/Eigenvalues>

#include "libgsp/BaseGraph.h"

namespace gsp {

/// Embedding of the nodes (GSPBox gsp_laplacian_eigenmaps): the solutions of L v = lambda D v for the `dim` smallest
/// eigenvalues after the first (constant) one, one node per row.  Undirected graph, positive degrees.
/// Dense eigendecomposition: O(n^3) time, O(n^2) memory.
inline Eigen::MatrixXd laplacianEigenmaps(const BaseGraph& graph, int dim = 2) {
    gsp::sparsematrix storage;
    const Eigen::MatrixXd W = Eigen::MatrixXd(graph.sparseWeights(storage).template cast<double>());
    const Eigen::Index n = W.rows();
    if (graph.isDirected() || dim < 1 || dim >= n) {
        throw std::invalid_argument("laplacianEigenmaps: needs an undirected graph and 1 <= dim < num_nodes");
    }
    const Eigen::VectorXd degrees = W.rowwise().sum();
    if (!(degrees.minCoeff() > 0.0)) throw std::invalid_argument("laplacianEigenmaps: every node needs a positive degree");

    // with v = D^-1/2 u it is the ordinary symmetric problem of the normalized laplacian
    const Eigen::VectorXd scale = degrees.cwiseSqrt().cwiseInverse();
    Eigen::MatrixXd normalized = -(scale.asDiagonal() * W * scale.asDiagonal());
    normalized.diagonal().array() += 1.0;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(normalized);
    if (solver.info() != Eigen::Success) throw std::runtime_error("laplacianEigenmaps: eigendecomposition failed");
    return scale.asDiagonal() * solver.eigenvectors().middleCols(1, dim);
}

}  // namespace gsp

#endif  // LIBGSP_SPECTRAL_LAPLACIANEIGENMAPS_H
