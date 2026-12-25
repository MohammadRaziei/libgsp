#ifndef LIBGSP_SPECTRAL_GRAPHPARTITIONER_H
#define LIBGSP_SPECTRAL_GRAPHPARTITIONER_H
#pragma once

#include "libgsp/utils/Export.h"
#include <vector>

#include <Eigen/Core>

#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Splits the vertices of a symmetric sparse matrix (the graph of its off-diagonal pattern, edge weight |M_ij|) into
/// clusters that are small and have few edges between them.  The clusters are what makes a block-diagonal
/// approximation M ~ blockdiag(M_c) useful: the fewer edges are cut, the closer its exact eigenvectors are to those of M.
///
/// Every implementation must keep the cluster size at most `maxSize` (the memory of the block eigenbasis is the sum of
/// the squared sizes) and must be cheap enough not to dominate: time and memory O(nnz) up to a logarithmic factor.
class GSP_API GraphPartitioner {
public:
    using Index = Eigen::Index;
    using SpRow = gsp::sparsematrix;

    struct Partition {
        std::vector<int> label;  ///< vertex -> cluster in [0, parts)
        int parts = 0;
    };

    virtual ~GraphPartitioner() = default;

    /// Every cluster is non-empty and has at most `maxSize` vertices (maxSize >= 1).
    virtual Partition partition(const SpRow& M, Index maxSize) const = 0;

    /// Fraction of the total edge weight that joins different clusters (0 = nothing cut).
    static double cutFraction(const SpRow& M, const Partition& p);
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_GRAPHPARTITIONER_H
