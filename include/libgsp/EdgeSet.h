//
// gsp::EdgeSet: the edges of an undirected graph, without weights, and the node-edge incidence operator on them.
// (A gsp::Edge is one edge with its weight; an EdgeSet is all the edges and holds no weights.)
//
// The edges are the pairs (i, j) with i < j, listed in strictly increasing (i, j) order, so an edge
// is found by binary search and a row of edges is contiguous. With edge weights w (one per edge):
//
//     S w : (S w)_i = sum of the weights of the edges incident to node i      ("degrees")
//     S' v: (S' v)_e = v_i + v_j for the edge e = (i, j)                      ("spread")
//
// EdgeGraph is an EdgeSet plus the weights; graph-learning solvers work on an EdgeSet and a plain weight
// vector, which is why it is a class of its own.
//

#ifndef LIBGSP_EDGESET_H
#define LIBGSP_EDGESET_H
#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gsp {

class EdgeSet {
public:
    using Index = Eigen::Index;
    template <class Scalar>
    using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

    EdgeSet() = default;

    // Edge e joins rows[e] and cols[e]. Requires rows[e] < cols[e] < nodes and strictly increasing (row, col)
    // order, otherwise std::invalid_argument is thrown.
    EdgeSet(Index nodes, std::vector<int> rows, std::vector<int> cols)
        : n_(nodes), rows_(std::move(rows)), cols_(std::move(cols)) {
        if (rows_.size() != cols_.size()) throw std::invalid_argument("EdgeSet: rows and cols differ in size");
        for (std::size_t e = 0; e < rows_.size(); ++e) {
            const int i = rows_[e], j = cols_[e];
            if (!(0 <= i && i < j && j < n_)) throw std::invalid_argument("EdgeSet: an edge needs 0 <= i < j < nodes");
            if (e > 0 && !(rows_[e - 1] < i || (rows_[e - 1] == i && cols_[e - 1] < j))) {
                throw std::invalid_argument("EdgeSet: edges must be sorted by (i, j) and unique");
            }
        }
    }

    Index nodes() const { return n_; }
    Index size() const { return static_cast<Index>(rows_.size()); }
    int row(Index e) const { return rows_[static_cast<std::size_t>(e)]; }
    int col(Index e) const { return cols_[static_cast<std::size_t>(e)]; }

    // The index of the edge joining i and j (in either order), if there is one. O(log E).
    std::optional<Index> find(int i, int j) const {
        if (i > j) std::swap(i, j);
        Index lo = 0, hi = size();
        while (lo < hi) {
            const Index mid = lo + (hi - lo) / 2;
            const int r = row(mid), c = col(mid);
            if (r < i || (r == i && c < j)) lo = mid + 1;
            else hi = mid;
        }
        if (lo < size() && row(lo) == i && col(lo) == j) return lo;
        return std::nullopt;
    }

    // out = S w
    template <class Derived, class Scalar>
    void degrees(const Eigen::MatrixBase<Derived>& w, Vector<Scalar>& out) const {
        out.setZero(n_);
        const Index m = size();
        for (Index e = 0; e < m; ++e) {
            const Scalar x = static_cast<Scalar>(w[e]);
            out[row(e)] += x;
            out[col(e)] += x;
        }
    }

    // out = S' v
    template <class Derived, class Scalar>
    void spread(const Eigen::MatrixBase<Derived>& v, Vector<Scalar>& out) const {
        const Index m = size();
        out.resize(m);
        for (Index e = 0; e < m; ++e) out[e] = static_cast<Scalar>(v[row(e)] + v[col(e)]);
    }

    // Upper bound of the spectral norm ||S||_2, by the Anderson-Morley bound
    //     ||S||_2^2 = lambda_max(D + A) <= max over edges (i,j) of (d_i + d_j).
    // Exact for regular graphs; the complete graph gives sqrt(2 (n - 1)), the value GSPBox uses.
    double operatorNormBound() const {
        std::vector<Index> degree(static_cast<std::size_t>(n_), 0);
        for (Index e = 0; e < size(); ++e) {
            ++degree[static_cast<std::size_t>(row(e))];
            ++degree[static_cast<std::size_t>(col(e))];
        }
        Index best = 0;
        for (Index e = 0; e < size(); ++e) {
            best = std::max(best, degree[static_cast<std::size_t>(row(e))] + degree[static_cast<std::size_t>(col(e))]);
        }
        return std::sqrt(static_cast<double>(best));
    }

private:
    Index n_ = 0;
    std::vector<int> rows_;
    std::vector<int> cols_;
};

} // namespace gsp

#endif // LIBGSP_EDGESET_H
