#ifndef LIBGSP_SPECTRAL_STRUCTUREDOPERATOR_H
#define LIBGSP_SPECTRAL_STRUCTUREDOPERATOR_H
#pragma once

#include "libgsp/utils/Export.h"
#include <vector>

#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// The symmetric operator  M = S + U B U^T  that is never formed: S sparse (n x n), B a small symmetric r x r matrix and
/// U the n x r indicator of a partition of the vertices into r parts (U_ip = 1 if vertex i is in part p).  A complete
/// multipartite graph with some edges added or removed is the typical example: its n^2 edges are never stored, and one
/// mat-vec costs nnz(S) + n.
class GSP_API StructuredOperator {
public:
    using Vec = gsp::densevector_t<double>;
    using Mat = gsp::densematrix;
    using Index = Eigen::Index;
    using SpRow = gsp::sparsematrix;

    /// Throws std::invalid_argument if the shapes do not match, `partOf` is not a partition into [0, r), or S or B is
    /// not symmetric.
    StructuredOperator(const SpRow& S, std::vector<int> partOf, const Mat& B);

    Index size() const { return n_; }
    /// Rough cost of one mat-vec, in operations.
    double matvecCost() const { return static_cast<double>(S_.nonZeros()) + 3.0 * static_cast<double>(n_); }
    /// Gershgorin bound: the row sum of |S| plus the row sum of |U B U^T| of that vertex's part, maximized over vertices.
    double gershgorin() const;
    /// y = M x
    void apply(const Vec& x, Vec& y) const;

private:
    Index n_;
    SpRow S_;
    std::vector<int> part_;
    Mat B_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_STRUCTUREDOPERATOR_H
