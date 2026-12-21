//
// gsp::StateMatrixGraph: the read-only traversal of the edges stored in an Eigen dense or sparse matrix.
//
// It only hands out plain Edge values. Writing an edge is the graph's business (BaseGraph::setEdgeWeight),
// which keeps its own invariants: see EdgeGenerator, which wraps each edge in an EdgeRef.
//
// Undirected: the upper triangle only (diagonal included). Edges with |weight| <= thresh are skipped.
//

#ifndef LIBGSP_STATEMATRIXGRAPH_H
#define LIBGSP_STATEMATRIXGRAPH_H
#pragma once

#include "libgsp/iterators/EdgeGenerator.h"
#include "libgsp/utils/Types.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace gsp {

namespace detail {
// The inner iterator of a sparse matrix; a dense matrix has none (a placeholder keeps the member declarable).
template <class M, bool = gsp::types::is_eigen_sparse<M>::value> struct InnerIteratorOf { using type = char; };
template <class M> struct InnerIteratorOf<M, true> { using type = typename M::InnerIterator; };
} // namespace detail

template <class Matrix>
class StateMatrixGraph final : public gsp::BaseStateEdgeGenerator {
    static constexpr bool is_dense_  = gsp::types::is_eigen_dense<Matrix>::value;
    static constexpr bool is_sparse_ = gsp::types::is_eigen_sparse<Matrix>::value;
    static_assert(is_dense_ || is_sparse_, "StateMatrixGraph<Matrix>: Matrix must be an Eigen dense Matrix or SparseMatrix.");

public:
    StateMatrixGraph(const Matrix* weights, bool is_directed, double thresh)
        : weights_(weights), is_directed_(is_directed), thresh_(thresh) {
        reset();
    }
    StateMatrixGraph(const StateMatrixGraph&) = delete;
    StateMatrixGraph& operator=(const StateMatrixGraph&) = delete;

    void reset() override {
        outer_ = 0;
        if constexpr (is_dense_) inner_ = is_directed_ ? 0 : outer_;
        else it_.reset();
    }

    std::optional<gsp::Edge> nextValue() override {
        if (!weights_) return std::nullopt;
        if constexpr (is_dense_) return nextDense();
        else return nextSparse();
    }

private:
    bool skipped(Eigen::Index r, Eigen::Index c, double w) const {
        return (!is_directed_ && r > c) || std::abs(w) <= thresh_;
    }

    // Dense: row by row; undirected starts each row at the diagonal.
    std::optional<gsp::Edge> nextDense() {
        const Eigen::Index n = weights_->rows();
        while (outer_ < n) {
            while (inner_ < n) {
                const Eigen::Index r = outer_, c = inner_++;
                const double w = static_cast<double>((*weights_)(r, c));
                if (!skipped(r, c, w)) return gsp::Edge(static_cast<uint32_t>(r), static_cast<uint32_t>(c), w);
            }
            ++outer_;
            inner_ = is_directed_ ? 0 : outer_;
        }
        return std::nullopt;
    }

    // Sparse: the stored entries, outer vector by outer vector (an iterator is made when its vector is reached).
    std::optional<gsp::Edge> nextSparse() {
        const Eigen::Index outer_size = weights_->outerSize();
        while (outer_ < outer_size) {
            if (!it_) it_.emplace(*weights_, static_cast<int>(outer_));
            if (!*it_) { it_.reset(); ++outer_; continue; }
            const Eigen::Index r = it_->row(), c = it_->col();
            const double w = static_cast<double>(it_->value());
            ++(*it_);
            if (!skipped(r, c, w)) return gsp::Edge(static_cast<uint32_t>(r), static_cast<uint32_t>(c), w);
        }
        return std::nullopt;
    }

    const Matrix* weights_;
    bool is_directed_;
    double thresh_;

    Eigen::Index outer_ = 0;                                  // dense: the row; sparse: the outer vector
    Eigen::Index inner_ = 0;                                  // dense: the column
    std::optional<typename detail::InnerIteratorOf<Matrix>::type> it_;   // sparse only
};

} // namespace gsp

#endif // LIBGSP_STATEMATRIXGRAPH_H
