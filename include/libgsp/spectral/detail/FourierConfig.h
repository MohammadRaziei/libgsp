#ifndef LIBGSP_SPECTRAL_FOURIERCONFIG_H
#define LIBGSP_SPECTRAL_FOURIERCONFIG_H
#pragma once

#include <Eigen/Core>
#include <cstdint>

#include "libgsp/spectral/SpectralTypes.h"

namespace gsp::detail {

/// The settings of one SparseGraphFourier, as the stages below the facade see them (the facade fills it from its
/// set...() calls).
struct FourierConfig {
    /// Smallest piece the iterative algorithm accepts.
    static constexpr Eigen::Index minIterativeSize = 24;

    FourierMethod method = FourierMethod::Auto;
    /// the caller promises that the matrix is positive semidefinite (saves one Lanczos run); otherwise it is detected
    /// (nonnegative diagonal and diagonal dominance) or assumed not to be
    bool psdKnown = false;
    /// shift-invert is allowed only if (nonzeros of L+U) per vertex <= memFactor * log2(n): the O(n log n) memory rule
    double memFactor = 12.0;
    /// ... and only if the estimated single-core time of one pass (measured on a few pilot windows) is <= this many hours
    double timeBudgetHours = 2.0;
    /// eigenvalues per window (shift-invert); 0 = automatic (16, or 32 when the factor is expensive)
    int windowSize = 0;
    /// target NORMALIZED error (relative to |x|).  Band algorithm: a guaranteed bound on the round-trip and Parseval error
    /// (the frame defect is at most 0.7 * tolerance).  Exact algorithm: the eigenvectors solve M v = theta v to about
    /// tolerance * 1e-2 relative to the spectral radius; its basis is always orthonormalized, so the round trip stays
    /// exact and a tighter tolerance only costs time.
    double tolerance = 1e-3;
    /// bands of the band frame (spectral resolution; memory is bandCount * n)
    int bandCount = 16;
    /// Chebyshev degree of the band frame; 0 = the smallest one whose frame defect is at most 0.7 * tolerance
    int bandDegree = 0;
    /// exact structure reductions (O(nnz); they remove the eigenvalues of large multiplicity)
    bool twins = true;
    /// connected pieces with at most this many vertices (after the twin reduction) are diagonalized exactly by a tiny
    /// dense solver (O(s^2) memory per piece); 0 switches that off (then every piece needs minIterativeSize vertices)
    int tinyBlock = 48;
    /// seeds every pseudo-random choice (all choices are deterministic)
    std::uint64_t seed = 0;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_FOURIERCONFIG_H
