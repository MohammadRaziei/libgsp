#ifndef LIBGSP_GRAPHLEARNINGUTILS_H
#define LIBGSP_GRAPHLEARNINGUTILS_H

#pragma once

// Small helpers that glue the pieces of the graph-learning pipeline together
// (kNN distances -> symmetrize -> theta -> learn -> threshold), ported from GSPBox:
//   gsp_symmetrize, "W(W < tol) = 0" and the Z_sorted matrix of gsp_demo_learn_graph_large.

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace gsp {

// How symmetrize() combines W and W^T.
enum class SymmetrizeMode {
    Full,     // max(W, W^T): copy the missing entries (GSPBox 'full'; for non-negative W)
    Average,  // (W + W^T) / 2
    None      // unchanged
};

// -----------------------------------------------------------------------------
// symmetrize
// -----------------------------------------------------------------------------

template <class Derived>
typename Derived::PlainObject symmetrize(const Eigen::MatrixBase<Derived>& W,
                                         SymmetrizeMode mode = SymmetrizeMode::Full) {
    using Plain = typename Derived::PlainObject;
    if (W.rows() != W.cols()) throw std::invalid_argument("symmetrize: matrix must be square");
    switch (mode) {
        case SymmetrizeMode::Full:    return Plain(W.cwiseMax(W.transpose()));
        case SymmetrizeMode::Average: return Plain((W + W.transpose()) / 2);
        case SymmetrizeMode::None:    return Plain(W);
    }
    throw std::invalid_argument("symmetrize: unknown mode");
}

template <class Scalar>
Eigen::SparseMatrix<Scalar> symmetrize(const Eigen::SparseMatrix<Scalar>& W,
                                       SymmetrizeMode mode = SymmetrizeMode::Full) {
    using Sparse = Eigen::SparseMatrix<Scalar>;
    if (W.rows() != W.cols()) throw std::invalid_argument("symmetrize: matrix must be square");
    switch (mode) {
        case SymmetrizeMode::None:
            return W;
        case SymmetrizeMode::Average: {
            Sparse Wt = W.transpose();
            Sparse R = (W + Wt) * Scalar(0.5);
            return R;
        }
        case SymmetrizeMode::Full: {
            // Every stored (i,j,v) also contributes (j,i,v); coinciding entries keep the maximum.
            std::vector<Eigen::Triplet<Scalar>> trips;
            trips.reserve(static_cast<size_t>(W.nonZeros()) * 2);
            for (int c = 0; c < W.outerSize(); ++c) {
                for (typename Sparse::InnerIterator it(W, c); it; ++it) {
                    trips.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value());
                    trips.emplace_back(static_cast<int>(it.col()), static_cast<int>(it.row()), it.value());
                }
            }
            Sparse R(W.rows(), W.cols());
            R.setFromTriplets(trips.begin(), trips.end(),
                              [](const Scalar& a, const Scalar& b) { return std::max(a, b); });
            R.makeCompressed();
            return R;
        }
    }
    throw std::invalid_argument("symmetrize: unknown mode");
}

// -----------------------------------------------------------------------------
// threshold: W(W < tol) = 0
// -----------------------------------------------------------------------------

// Dense: entries below tol become 0.
template <class Derived>
typename Derived::PlainObject threshold(const Eigen::MatrixBase<Derived>& W,
                                        typename Derived::Scalar tol) {
    using Plain = typename Derived::PlainObject;
    return Plain((W.array() >= tol).select(W, typename Derived::Scalar(0)));
}

// Sparse: entries below tol are removed from the pattern (so nonZeros() is the edge count).
template <class Scalar>
Eigen::SparseMatrix<Scalar> threshold(const Eigen::SparseMatrix<Scalar>& W, Scalar tol) {
    using Sparse = Eigen::SparseMatrix<Scalar>;
    std::vector<Eigen::Triplet<Scalar>> trips;
    trips.reserve(static_cast<size_t>(W.nonZeros()));
    for (int c = 0; c < W.outerSize(); ++c) {
        for (typename Sparse::InnerIterator it(W, c); it; ++it) {
            if (it.value() >= tol) {
                trips.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value());
            }
        }
    }
    Sparse R(W.rows(), W.cols());
    R.setFromTriplets(trips.begin(), trips.end());
    R.makeCompressed();
    return R;
}

// -----------------------------------------------------------------------------
// sortedNeighborValues: the "Z_sorted" of GSPBox
// -----------------------------------------------------------------------------

// For a (directed) sparse neighbour matrix D (row i = neighbours of node i, e.g. the output of a
// kNN search with squared distances), returns the dense n x m matrix whose row i holds the
// stored values of row i in ascending order, ignoring the diagonal (the node itself). Feed it
// to GraphLearningLogDegrees::calc_theta(Z_sorted, k, geom_mean, /*is_sorted=*/true).
// Throws std::invalid_argument if the rows do not all have the same number of neighbours.
template <class Scalar>
Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>
sortedNeighborValues(const Eigen::SparseMatrix<Scalar>& D) {
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    const Eigen::SparseMatrix<Scalar, Eigen::RowMajor> R(D);

    std::vector<std::vector<Scalar>> rows(static_cast<size_t>(R.rows()));
    size_t m = 0;
    for (int i = 0; i < R.outerSize(); ++i) {
        auto& row = rows[static_cast<size_t>(i)];
        for (typename Eigen::SparseMatrix<Scalar, Eigen::RowMajor>::InnerIterator it(R, i); it; ++it) {
            if (it.col() != i) row.push_back(it.value());
        }
        std::sort(row.begin(), row.end());
        if (i == 0) m = row.size();
        else if (row.size() != m) {
            throw std::invalid_argument("sortedNeighborValues: rows have different numbers of neighbours");
        }
    }

    Dense Z(R.rows(), static_cast<Eigen::Index>(m));
    for (Eigen::Index i = 0; i < Z.rows(); ++i)
        for (Eigen::Index j = 0; j < Z.cols(); ++j)
            Z(i, j) = rows[static_cast<size_t>(i)][static_cast<size_t>(j)];
    return Z;
}

} // namespace gsp

#endif // LIBGSP_GRAPHLEARNINGUTILS_H
