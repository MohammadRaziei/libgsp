#ifndef LIBGSP_SPECTRAL_TRANSFORMBUILDER_H
#define LIBGSP_SPECTRAL_TRANSFORMBUILDER_H
#pragma once

#include "libgsp/utils/Export.h"
#include <memory>
#include <vector>

#include "libgsp/spectral/detail/FourierAlgorithmReport.h"
#include "libgsp/spectral/detail/FourierConfig.h"
#include "libgsp/spectral/detail/SpectralTransform.h"
#include "libgsp/spectral/detail/StructuredOperator.h"
#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Assembles the transform of a matrix from its stages:
///
///   1. twin vertices        -> TwinReduction (exact, decorates the rest)
///   2. small pieces         -> DenseBlock    (exact, one per connected piece of at most tinyBlock vertices)
///   3. everything else      -> an iterative algorithm chosen by FourierAlgorithmSelector
///
/// and reports what it did.
class GSP_API TransformBuilder {
public:
    using Index = Eigen::Index;
    using SpRow = gsp::sparsematrix;

    /// What the exact stages took away, and what was left for the algorithm.
    struct Reductions {
        Index reducedSize = 0;  ///< size of the quotient after the twin reduction
        Index twinClasses = 0;  ///< twin classes with at least two vertices
        Index twinVectors = 0;  ///< exact eigenvectors they give
        Index tinyBlocks = 0;   ///< small connected pieces diagonalized exactly
        Index tinyVertices = 0;
        Index solvedSize = 0;   ///< 0: everything was analytic
    };

    struct Result {
        std::unique_ptr<SpectralTransform> root;
        FourierAlgorithmReport report;
        Reductions reductions;
    };

    explicit TransformBuilder(const FourierConfig& config) : config_(config) {}

    /// The matrix itself if it is symmetric (the common case: one copy and nothing else), else (L + L^T) / 2.  Throws
    /// std::invalid_argument if it is not square, empty or not symmetric to rounding accuracy.
    static SpRow symmetrized(const SpRow& L);

    /// `M` is symmetric (see symmetrized()).
    Result build(SpRow M) const;

    /// The band algorithm on a structured operator (it has no factorization, so no other algorithm applies).
    Result buildStructured(std::shared_ptr<const StructuredOperator> op) const;

private:
    /// nonnegative diagonal and d_i >= sum_{j != i} |M_ij|  (Gershgorin: then M is positive semidefinite)
    static bool diagDominantPsd(const SpRow& M);
    /// connected components over the off-diagonal pattern; label[v] in [0, count)
    static std::vector<int> components(const SpRow& M, int& count);

    FourierConfig config_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_TRANSFORMBUILDER_H
