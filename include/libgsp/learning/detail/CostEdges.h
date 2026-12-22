
#ifndef LIBGSP_LEARNING_DETAIL_COSTEDGES_H
#define LIBGSP_LEARNING_DETAIL_COSTEDGES_H

#pragma once

// The matrix side of graph learning. The solvers work on an EdgeTopology and a vector with one entry per
// edge; these functions move between that and the Eigen matrices a caller has:
//
//   edgesFromCost   the edges of a symmetric cost matrix, and the cost of each edge
//   gatherOnEdges   the values of a matrix on the edges (a prior, a starting point)
//   matrixFromEdges the symmetric n x n matrix holding an edge vector

#include "libgsp/EdgeTopology.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace gsp {
namespace learning {
namespace detail {

template <class Scalar>
using Vec = gsp::EdgeTopology::Vector<Scalar>;

template <class M>
inline constexpr bool is_sparse_matrix_v = std::is_base_of<Eigen::SparseMatrixBase<M>, M>::value;

inline void requireSquare(Eigen::Index r, Eigen::Index c) {
    if (r != c) throw std::invalid_argument("graph learning: the matrix must be square");
}

inline void requireSame(double a, double b) {
    if (!(std::abs(a - b) <= 1e-6 * std::max(std::abs(a), std::abs(b)) + 1e-300)) {
        throw std::invalid_argument("graph learning: the cost matrix must be symmetric and free of NaN");
    }
}

// dense Z : every pair i < j is an edge (the diagonal is ignored)
// sparse Z: every stored off-diagonal entry is an edge; a pair stored in only one triangle counts too,
//           so directed kNN matrices and upper-triangular matrices both work
// A pair given twice must have the same value (relative 1e-6), otherwise Z is not symmetric and
// std::invalid_argument is thrown, as it is for NaN.
template <class Derived, class Scalar>
gsp::EdgeTopology edgesFromCost(const Eigen::MatrixBase<Derived>& Z, Vec<Scalar>& cost) {
    requireSquare(Z.rows(), Z.cols());
    const Eigen::Index n = Z.rows();
    const Eigen::Index m = n * (n - 1) / 2;
    std::vector<int> rows, cols;
    rows.reserve(static_cast<size_t>(m));
    cols.reserve(static_cast<size_t>(m));
    cost.resize(m);
    Eigen::Index e = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = i + 1; j < n; ++j) {
            const Scalar a = Z(i, j);
            requireSame(static_cast<double>(a), static_cast<double>(Z(j, i)));
            rows.push_back(static_cast<int>(i));
            cols.push_back(static_cast<int>(j));
            cost[e++] = a;
        }
    }
    return gsp::EdgeTopology(n, std::move(rows), std::move(cols));
}

template <class Scalar, int Options, class StorageIndex, class CostScalar>
gsp::EdgeTopology edgesFromCost(const Eigen::SparseMatrix<Scalar, Options, StorageIndex>& Z, Vec<CostScalar>& cost) {
    using Sparse = Eigen::SparseMatrix<Scalar, Options, StorageIndex>;
    requireSquare(Z.rows(), Z.cols());
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(static_cast<size_t>(Z.nonZeros()));
    for (int o = 0; o < Z.outerSize(); ++o) {
        for (typename Sparse::InnerIterator it(Z, o); it; ++it) {
            const int r = static_cast<int>(it.row()), c = static_cast<int>(it.col());
            if (r == c) continue;
            const double v = static_cast<double>(it.value());
            requireSame(v, v);   // NaN check
            triplets.emplace_back(std::min(r, c), std::max(r, c), v);
        }
    }
    // The upper triangle in row-major order is the edge list: sorted by (i, j), a pair stored in both
    // triangles merged (its two values must agree).
    Eigen::SparseMatrix<double, Eigen::RowMajor> upper(Z.rows(), Z.cols());
    upper.setFromTriplets(triplets.begin(), triplets.end(), [](double a, double b) {
        requireSame(a, b);
        return a;
    });
    const auto m = static_cast<size_t>(upper.nonZeros());
    std::vector<int> rows, cols;
    rows.reserve(m);
    cols.reserve(m);
    for (int i = 0; i < upper.outerSize(); ++i) {
        for (int k = upper.outerIndexPtr()[i]; k < upper.outerIndexPtr()[i + 1]; ++k) {
            rows.push_back(i);
            cols.push_back(upper.innerIndexPtr()[k]);
        }
    }
    cost.resize(static_cast<Eigen::Index>(m));
    for (size_t e = 0; e < m; ++e) cost[static_cast<Eigen::Index>(e)] = static_cast<CostScalar>(upper.valuePtr()[e]);
    return gsp::EdgeTopology(Z.rows(), std::move(rows), std::move(cols));
}

// Values of M on the edges (taken from the upper triangle; for sparse M a value stored only in the
// lower triangle is used as well). Entries that are not stored read as 0.
template <class Scalar, class Derived>
Vec<Scalar> gatherOnEdges(const gsp::EdgeTopology& edges, const Eigen::MatrixBase<Derived>& M) {
    requireSquare(M.rows(), M.cols());
    if (M.rows() != edges.nodes()) throw std::invalid_argument("graph learning: matrix size does not match the cost matrix");
    Vec<Scalar> out(edges.size());
    for (Eigen::Index e = 0; e < edges.size(); ++e) out[e] = static_cast<Scalar>(M(edges.row(e), edges.col(e)));
    return out;
}

template <class Scalar, class S2, int Options, class StorageIndex>
Vec<Scalar> gatherOnEdges(const gsp::EdgeTopology& edges, const Eigen::SparseMatrix<S2, Options, StorageIndex>& M) {
    requireSquare(M.rows(), M.cols());
    if (M.rows() != edges.nodes()) throw std::invalid_argument("graph learning: matrix size does not match the cost matrix");
    Vec<Scalar> out(edges.size());
    for (Eigen::Index e = 0; e < edges.size(); ++e) {
        S2 v = M.coeff(edges.row(e), edges.col(e));
        if (v == S2(0)) v = M.coeff(edges.col(e), edges.row(e));
        out[e] = static_cast<Scalar>(v);
    }
    return out;
}

// The symmetric n x n matrix holding w on the edges (dense: zeros elsewhere; sparse: the pattern is
// exactly the edge set, both triangles, explicit zeros included).
template <class Matrix, class Scalar>
Matrix matrixFromEdges(const gsp::EdgeTopology& edges, const Vec<Scalar>& w) {
    using Out = typename Matrix::Scalar;
    const Eigen::Index n = edges.nodes();
    if constexpr (is_sparse_matrix_v<Matrix>) {
        std::vector<Eigen::Triplet<Out>> trips;
        trips.reserve(static_cast<size_t>(edges.size()) * 2);
        for (Eigen::Index e = 0; e < edges.size(); ++e) {
            trips.emplace_back(edges.row(e), edges.col(e), static_cast<Out>(w[e]));
            trips.emplace_back(edges.col(e), edges.row(e), static_cast<Out>(w[e]));
        }
        Matrix W(n, n);
        W.setFromTriplets(trips.begin(), trips.end());
        W.makeCompressed();
        return W;
    } else {
        Matrix W = Matrix::Zero(n, n);
        for (Eigen::Index e = 0; e < edges.size(); ++e) {
            W(edges.row(e), edges.col(e)) = static_cast<Out>(w[e]);
            W(edges.col(e), edges.row(e)) = static_cast<Out>(w[e]);
        }
        return W;
    }
}

} // namespace detail
} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_DETAIL_COSTEDGES_H
