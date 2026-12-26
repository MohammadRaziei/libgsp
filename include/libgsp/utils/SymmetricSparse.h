//
// Conversion of a dense or sparse Eigen matrix to a checked symmetric gsp::sparsematrix.
//

#ifndef LIBGSP_UTILS_SYMMETRICSPARSE_H
#define LIBGSP_UTILS_SYMMETRICSPARSE_H
#pragma once

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Memory O(n + E); a dense input is scanned in O(n^2).
template <class Derived>
gsp::sparsematrix symmetricSparse(const Derived& s) {
    if (s.rows() != s.cols()) throw std::invalid_argument("The matrix must be square.");
    gsp::sparsematrix out;
    if constexpr (std::is_base_of_v<Eigen::SparseMatrixBase<Derived>, Derived>)
        out = s.template cast<double>();
    else
        out = s.template cast<double>().sparseView();

    const gsp::sparsematrix transposed = out.transpose();
    if ((out - transposed).norm() > 1e-10 * out.norm()) throw std::invalid_argument("The matrix must be symmetric.");
    return out;
}

/// Throws if a connected component of s has no node with observed(i) != 0: the missing values would not be unique.
inline void requireObservedComponents(const gsp::sparsematrix& s, const Eigen::VectorXd& observed) {
    std::vector<char> visited(static_cast<std::size_t>(s.rows()), 0);
    std::vector<Eigen::Index> stack;
    for (Eigen::Index i = 0; i < observed.size(); ++i) {
        if (observed(i) == 0.0) continue;
        visited[i] = 1;
        stack.push_back(i);
    }
    while (!stack.empty()) {
        const Eigen::Index i = stack.back();
        stack.pop_back();
        for (gsp::sparsematrix::InnerIterator it(s, i); it; ++it) {
            if (it.value() == 0.0 || visited[it.col()]) continue;
            visited[it.col()] = 1;
            stack.push_back(it.col());
        }
    }
    for (const char v : visited)
        if (!v) throw std::invalid_argument("A connected component has no observed node.");
}

}  // namespace gsp::detail

#endif  // LIBGSP_UTILS_SYMMETRICSPARSE_H
