#ifndef LIBGSP_LEARNING_DETAIL_EDGESET_H
#define LIBGSP_LEARNING_DETAIL_EDGESET_H

#pragma once

// EdgeSet: the topology of an undirected graph as a list of edges (i < j), together with the
// node-edge incidence operator
//
//     S  w : (S w)_i = sum of the weights of the edges incident to node i   ("degrees")
//     S' v : (S' v)_e = v_i + v_j for the edge e = (i, j)
//
// Graph-learning solvers work on the edge vector w instead of an n x n matrix: half the memory,
// no wasted work on the diagonal / the redundant triangle, and the same code for dense and sparse
// problems. EdgeSet is also the adapter between that representation and Eigen matrices
// (fromCost / gather / toMatrix).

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
using Vec = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

template <class M>
inline constexpr bool is_sparse_matrix_v = std::is_base_of<Eigen::SparseMatrixBase<M>, M>::value;

class EdgeSet {
public:
    EdgeSet() = default;

    Eigen::Index nodes() const { return n_; }
    Eigen::Index size() const { return static_cast<Eigen::Index>(rows_.size()); }
    int row(Eigen::Index e) const { return rows_[static_cast<size_t>(e)]; }
    int col(Eigen::Index e) const { return cols_[static_cast<size_t>(e)]; }

    // out = S w
    template <class Scalar>
    void degrees(const Vec<Scalar>& w, Vec<Scalar>& out) const {
        out.setZero(n_);
        const Eigen::Index m = size();
        for (Eigen::Index e = 0; e < m; ++e) {
            const Scalar x = w[e];
            out[rows_[static_cast<size_t>(e)]] += x;
            out[cols_[static_cast<size_t>(e)]] += x;
        }
    }

    // out = S' v
    template <class Scalar>
    void spread(const Vec<Scalar>& v, Vec<Scalar>& out) const {
        const Eigen::Index m = size();
        out.resize(m);
        for (Eigen::Index e = 0; e < m; ++e) {
            out[e] = v[rows_[static_cast<size_t>(e)]] + v[cols_[static_cast<size_t>(e)]];
        }
    }

    // Upper bound of the spectral norm ||S||_2, by the Anderson-Morley bound
    //     ||S||_2^2 = lambda_max(D + A) <= max over edges (i,j) of (d_i + d_j).
    // Exact for regular graphs; the complete graph gives sqrt(2 (n - 1)), the value GSPBox uses.
    double operatorNormBound() const {
        std::vector<Eigen::Index> degree(static_cast<size_t>(n_), 0);
        for (size_t e = 0; e < rows_.size(); ++e) {
            ++degree[static_cast<size_t>(rows_[e])];
            ++degree[static_cast<size_t>(cols_[e])];
        }
        Eigen::Index best = 0;
        for (size_t e = 0; e < rows_.size(); ++e) {
            best = std::max(best, degree[static_cast<size_t>(rows_[e])] + degree[static_cast<size_t>(cols_[e])]);
        }
        return std::sqrt(static_cast<double>(best));
    }

    // -------------------------------------------------------------------------
    // Adapters from / to matrices
    // -------------------------------------------------------------------------

    // Builds the edge set of a symmetric cost matrix and returns the cost of each edge.
    //   dense Z : every pair i < j is an edge (the diagonal is ignored)
    //   sparse Z: every stored off-diagonal entry is an edge; a pair stored in only one triangle
    //             counts too, so directed kNN matrices and upper-triangular matrices both work
    // A pair given twice must have the same value (relative 1e-6), otherwise Z is not symmetric
    // and std::invalid_argument is thrown, as it is for NaN.
    template <class Derived, class Scalar>
    static EdgeSet fromCost(const Eigen::MatrixBase<Derived>& Z, Vec<Scalar>& cost) {
        requireSquare(Z.rows(), Z.cols());
        const Eigen::Index n = Z.rows();
        EdgeSet set;
        set.n_ = n;
        const Eigen::Index m = n * (n - 1) / 2;
        set.rows_.reserve(static_cast<size_t>(m));
        set.cols_.reserve(static_cast<size_t>(m));
        cost.resize(m);
        Eigen::Index e = 0;
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = i + 1; j < n; ++j) {
                const Scalar a = Z(i, j);
                requireSame(static_cast<double>(a), static_cast<double>(Z(j, i)));
                set.rows_.push_back(static_cast<int>(i));
                set.cols_.push_back(static_cast<int>(j));
                cost[e++] = a;
            }
        }
        return set;
    }

    template <class Scalar, int Options, class StorageIndex, class CostScalar>
    static EdgeSet fromCost(const Eigen::SparseMatrix<Scalar, Options, StorageIndex>& Z, Vec<CostScalar>& cost) {
        requireSquare(Z.rows(), Z.cols());
        struct Entry { int i; int j; double v; };
        std::vector<Entry> entries;
        entries.reserve(static_cast<size_t>(Z.nonZeros()));
        for (int o = 0; o < Z.outerSize(); ++o) {
            for (typename Eigen::SparseMatrix<Scalar, Options, StorageIndex>::InnerIterator it(Z, o); it; ++it) {
                const int r = static_cast<int>(it.row()), c = static_cast<int>(it.col());
                if (r == c) continue;
                entries.push_back({std::min(r, c), std::max(r, c), static_cast<double>(it.value())});
            }
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return a.i != b.i ? a.i < b.i : a.j < b.j;
        });

        EdgeSet set;
        set.n_ = Z.rows();
        std::vector<CostScalar> values;
        for (size_t t = 0; t < entries.size(); ++t) {
            if (t > 0 && entries[t].i == entries[t - 1].i && entries[t].j == entries[t - 1].j) {
                requireSame(entries[t - 1].v, entries[t].v);
                continue;
            }
            requireSame(entries[t].v, entries[t].v);   // NaN check
            set.rows_.push_back(entries[t].i);
            set.cols_.push_back(entries[t].j);
            values.push_back(static_cast<CostScalar>(entries[t].v));
        }
        cost = Eigen::Map<Vec<CostScalar>>(values.data(), static_cast<Eigen::Index>(values.size()));
        return set;
    }

    // Values of M on the edges (taken from the upper triangle; for sparse M a value stored only
    // in the lower triangle is used as well). Entries that are not stored read as 0.
    template <class Scalar, class Derived>
    Vec<Scalar> gather(const Eigen::MatrixBase<Derived>& M) const {
        requireSquare(M.rows(), M.cols());
        checkNodes(M.rows());
        Vec<Scalar> out(size());
        for (Eigen::Index e = 0; e < size(); ++e) out[e] = static_cast<Scalar>(M(row(e), col(e)));
        return out;
    }

    template <class Scalar, class S2, int Options, class StorageIndex>
    Vec<Scalar> gather(const Eigen::SparseMatrix<S2, Options, StorageIndex>& M) const {
        requireSquare(M.rows(), M.cols());
        checkNodes(M.rows());
        Vec<Scalar> out(size());
        for (Eigen::Index e = 0; e < size(); ++e) {
            S2 v = M.coeff(row(e), col(e));
            if (v == S2(0)) v = M.coeff(col(e), row(e));
            out[e] = static_cast<Scalar>(v);
        }
        return out;
    }

    // The symmetric n x n matrix holding w on the edges (dense: zeros elsewhere; sparse: the
    // pattern is exactly the edge set, both triangles, explicit zeros included).
    template <class Matrix, class Scalar>
    Matrix toMatrix(const Vec<Scalar>& w) const {
        using Out = typename Matrix::Scalar;
        if constexpr (is_sparse_matrix_v<Matrix>) {
            std::vector<Eigen::Triplet<Out>> trips;
            trips.reserve(static_cast<size_t>(size()) * 2);
            for (Eigen::Index e = 0; e < size(); ++e) {
                trips.emplace_back(row(e), col(e), static_cast<Out>(w[e]));
                trips.emplace_back(col(e), row(e), static_cast<Out>(w[e]));
            }
            Matrix W(n_, n_);
            W.setFromTriplets(trips.begin(), trips.end());
            W.makeCompressed();
            return W;
        } else {
            Matrix W = Matrix::Zero(n_, n_);
            for (Eigen::Index e = 0; e < size(); ++e) {
                W(row(e), col(e)) = static_cast<Out>(w[e]);
                W(col(e), row(e)) = static_cast<Out>(w[e]);
            }
            return W;
        }
    }

private:
    static void requireSquare(Eigen::Index r, Eigen::Index c) {
        if (r != c) throw std::invalid_argument("graph learning: the matrix must be square");
    }
    void checkNodes(Eigen::Index n) const {
        if (n != n_) throw std::invalid_argument("graph learning: matrix size does not match the cost matrix");
    }
    static void requireSame(double a, double b) {
        if (!(std::abs(a - b) <= 1e-6 * std::max(std::abs(a), std::abs(b)) + 1e-300)) {
            throw std::invalid_argument("graph learning: the cost matrix must be symmetric and free of NaN");
        }
    }

    Eigen::Index n_ = 0;
    std::vector<int> rows_;
    std::vector<int> cols_;
};

} // namespace detail
} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_DETAIL_EDGESET_H
