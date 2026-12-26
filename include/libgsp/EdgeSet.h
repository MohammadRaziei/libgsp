//
// gsp::EdgeSet: the edges of a graph, without weights, and the node-edge incidence operator on them.
// (A gsp::Edge is one edge with its weight; an EdgeSet is all the edges and holds no weights.)
//
// The edges are pairs (i, j), listed in strictly increasing (i, j) order, so an edge is found by binary search and
// a row of edges is contiguous.  Undirected (default): i <= j, one entry per edge.  Directed: any (i, j), the edge
// i -> j.  i = j is a self-loop.  With edge weights w (one per edge), as the row sums of the weight matrix:
//
//     S w : undirected, the sum of the weights of the edges at node i (a self-loop once); directed, of those
//           leaving node i                                                            ("degrees")
//     S' v: the adjoint: v_i + v_j, or v_i for a self-loop or a directed edge         ("spread")
//
// The graph-learning solvers need an undirected set without self-loops.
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

    // Edge e joins rows[e] and cols[e]. Requires indices in [0, nodes), rows[e] <= cols[e] unless directed, and
    // strictly increasing (row, col) order, otherwise std::invalid_argument is thrown.
    EdgeSet(Index nodes, std::vector<int> rows, std::vector<int> cols, bool directed = false)
        : n_(nodes), rows_(std::move(rows)), cols_(std::move(cols)), directed_(directed) {
        if (rows_.size() != cols_.size()) throw std::invalid_argument("EdgeSet: rows and cols differ in size");
        for (std::size_t e = 0; e < rows_.size(); ++e) {
            const int i = rows_[e], j = cols_[e];
            if (!(0 <= i && i < n_ && 0 <= j && j < n_)) throw std::invalid_argument("EdgeSet: node index out of range");
            if (!directed_ && i > j) throw std::invalid_argument("EdgeSet: an undirected edge needs i <= j");
            if (i == j) has_loops_ = true;
            if (e > 0 && !(rows_[e - 1] < i || (rows_[e - 1] == i && cols_[e - 1] < j))) {
                throw std::invalid_argument("EdgeSet: edges must be sorted by (i, j) and unique");
            }
        }
    }

    Index nodes() const { return n_; }
    bool isDirected() const { return directed_; }
    bool hasSelfLoops() const { return has_loops_; }
    Index size() const { return static_cast<Index>(rows_.size()); }
    int row(Index e) const { return rows_[static_cast<std::size_t>(e)]; }
    int col(Index e) const { return cols_[static_cast<std::size_t>(e)]; }

    // The index of the edge from i to j (in either order if undirected), if there is one. O(log E).
    std::optional<Index> find(int i, int j) const {
        if (!directed_ && i > j) std::swap(i, j);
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
            if (!directed_ && col(e) != row(e)) out[col(e)] += x;
        }
    }

    // out = S' v
    template <class Derived, class Scalar>
    void spread(const Eigen::MatrixBase<Derived>& v, Vector<Scalar>& out) const {
        const Index m = size();
        out.resize(m);
        for (Index e = 0; e < m; ++e) out[e] = directed_ || row(e) == col(e) ? static_cast<Scalar>(v[row(e)])
                                                   : static_cast<Scalar>(v[row(e)] + v[col(e)]);
    }

    // Upper bound of the spectral norm ||S||_2, by the Anderson-Morley bound
    //     ||S||_2^2 = lambda_max(D + A) <= max over edges (i,j) of (d_i + d_j).
    // Exact for regular graphs; the complete graph gives sqrt(2 (n - 1)), the value GSPBox uses.
    double operatorNormBound() const {
        if (directed_ || has_loops_) throw std::logic_error("EdgeSet: this needs an undirected set without self-loops");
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
    bool directed_ = false;
    bool has_loops_ = false;
};

} // namespace gsp

#endif // LIBGSP_EDGESET_H
