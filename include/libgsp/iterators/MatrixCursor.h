// The traversal of the edges stored in a weight matrix, dense or sparse (a State of gsp::detail::EdgeCursor).
#ifndef LIBGSP_MATRIXCURSOR_H
#define LIBGSP_MATRIXCURSOR_H
#pragma once

#include <cmath>
#include <cstdint>
#include <optional>

#include "libgsp/BaseGraph.h"
#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Edges with |weight| <= thresh are left out, and so is the lower triangle of an undirected graph. The matrix is
/// read through its accessors at every step, so writing weights during a traversal is safe.
template <class Matrix>
class MatrixCursor {
    static constexpr bool is_sparse_ = gsp::types::is_eigen_sparse<Matrix>::value;
    static_assert(is_sparse_ || gsp::types::is_eigen_dense<Matrix>::value, "MatrixCursor: an Eigen Matrix or SparseMatrix");

public:
    MatrixCursor(const Matrix* weights, bool is_directed, double thresh)
        : weights_(weights), thresh_(thresh), is_directed_(is_directed) {}

    void reset() { outer_ = inner_ = 0; }

    std::optional<gsp::Edge> next() {
        if constexpr (is_sparse_) {
            // outer vector by outer vector; inner_ is the offset in it
            for (const Eigen::Index outer_size = weights_->outerSize(); outer_ < outer_size; ++outer_, inner_ = 0) {
                const Eigen::Index begin = weights_->outerIndexPtr()[outer_];
                const Eigen::Index end = weights_->innerNonZeroPtr() ? begin + weights_->innerNonZeroPtr()[outer_]
                                                                     : static_cast<Eigen::Index>(weights_->outerIndexPtr()[outer_ + 1]);
                while (begin + inner_ < end) {
                    const Eigen::Index k = begin + inner_++;
                    const Eigen::Index other = weights_->innerIndexPtr()[k];
                    const Eigen::Index r = Matrix::IsRowMajor ? outer_ : other, c = Matrix::IsRowMajor ? other : outer_;
                    const double w = static_cast<double>(weights_->valuePtr()[k]);
                    if (kept(r, c, w)) return edge(r, c, w);
                }
            }
        } else {
            // row by row; an undirected graph starts each row at the diagonal
            for (const Eigen::Index n = weights_->rows(); outer_ < n; ++outer_, inner_ = 0) {
                if (!is_directed_ && inner_ < outer_) inner_ = outer_;
                while (inner_ < n) {
                    const Eigen::Index c = inner_++;
                    const double w = static_cast<double>((*weights_)(outer_, c));
                    if (kept(outer_, c, w)) return edge(outer_, c, w);
                }
            }
        }
        return std::nullopt;
    }

private:
    bool kept(Eigen::Index r, Eigen::Index c, double w) const { return (is_directed_ || r <= c) && !(std::abs(w) <= thresh_); }
    static gsp::Edge edge(Eigen::Index r, Eigen::Index c, double w) {
        return gsp::Edge(static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(c), w);
    }

    const Matrix* weights_;
    Eigen::Index outer_ = 0;
    Eigen::Index inner_ = 0;
    double thresh_;
    bool is_directed_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_MATRIXCURSOR_H
